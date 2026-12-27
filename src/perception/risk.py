"""Carpismaya kalan sure ve uyari (v2).

Sure kutunun buyumesinden geliyor (`ranging.approach`), mesafeden degil. v1
mesafeyi zemine degen satirdan okuyup zamana gore turevini aliyordu. KITTI'nin
lazeriyle olculunce o yontemin sureleri gercegin yaklasik yarisi cikti ve
guzergahtaki uyarilarin cogu yanlisti. Olcumler docs/hata-analizi.md icinde.

Degismeyen uc karar:

1. **Zaman kare sayisiyla degil saniyeyle olculur.** Nesne ortulup geri
   geldiginde iki gozlem arasinda 1 kare de olabilir 8 kare de.

2. **Hiz iki noktadan degil, pencereye uydurulan dogrudan cikar.** Ardisik iki
   kare arasindaki fark, tespit kutusunun titremesi yaninda kaybolur.

3. **Yetersiz veride sayi uretilmez.** Uydurma kendi standart hatasini da
   veriyor. Hata, degerin beste birinden buyukse ekrana sure yazilmaz.

Guzergah kapisi kalibrasyon varsa metreyle, yoksa nesnenin kendi eniyle
olculuyor. Yani sure kalibrasyonsuz bir videoda da uretilebiliyor.
"""

from __future__ import annotations

from collections import defaultdict, deque
from dataclasses import dataclass
from enum import Enum

from .config import RiskConfig
from .detection import Detection
from .ranging import approach

#: Kalibrasyon yokken yanal uzaklik aracin kendi eniyle olculur (metre).
#: KITTI'de lazerle olculen 12 otomobilin goruntudeki eni medyan 1.84 m.
VEHICLE_WIDTH = 1.84


class RiskLevel(str, Enum):
    """Nesnenin risk sinifi."""

    NONE = "yok"
    WARNING = "uyari"
    CRITICAL = "kritik"


@dataclass
class Motion:
    """Bir izin cikarilmis hareket durumu."""

    track_id: int
    #: Kameradan uzaklik (metre). Kamera kalibre degilse None.
    distance_m: float | None
    #: Yaklasma hizi (m/s, ARTI = yaklasiyor). Mesafe bilinmiyorsa None.
    closing_speed: float | None
    #: Carpismaya kalan sure (saniye). Hesaplanamadiysa None.
    ttc_s: float | None
    level: RiskLevel
    #: Uydurmada kullanilan gozlem sayisi
    observations: int


class RiskEstimator:
    """Iz gecmisinden carpismaya kalan sureyi cikarir."""

    def __init__(self, config: RiskConfig | None = None) -> None:
        self.config = config or RiskConfig()
        #: iz kimligi -> (zaman_s, kutu boyu) gecmisi
        self._history: dict[int, deque[tuple[float, float]]] = defaultdict(
            lambda: deque(maxlen=240)
        )
        self.motions: dict[int, Motion] = {}

        #: Calistirma boyunca biriken sayimlar - `summary()` bunlari raporlar.
        self._in_path = 0
        self._with_ttc = 0
        self._tracks_seen: set[int] = set()
        self._critical_tracks: set[int] = set()
        self._warning_tracks: set[int] = set()
        self._least: tuple[float, int, float | None] | None = None

    def update(self, detections: list[Detection], timestamp: float, width: int) -> dict[int, Motion]:
        """Bu karedeki nesnelerin hareket durumunu gunceller.

        Args:
            detections: `Ranger.update` ile boyu (ve varsa yeri) yazilmis nesneler.
            timestamp: Karenin kaynak videodaki zamani (saniye).
            width: Goruntunun genisligi (piksel), kalibrasyonsuz guzergah kapisi icin.
        """
        self.motions = {}
        for det in detections:
            det.ttc, det.risk = None, None
            if det.track_id is None:
                continue
            history = self._history[det.track_id]
            # Gecmis her nesne icin tutulur: koridor disindaki bir nesne sonra
            # koridora girerse hazir bir gecmisi olsun.
            if det.tall is not None:
                history.append((timestamp, det.tall))
            if det.tall is None or not self._ahead(det, width) or det.conf < self.config.min_confidence:
                motion = Motion(det.track_id, det.distance_m, None, None, RiskLevel.NONE, 0)
            else:
                motion = self._estimate(det, history, timestamp)
                self._record(motion)
            self.motions[det.track_id] = motion
            det.ttc = motion.ttc_s
            det.risk = motion.level.value
        return self.motions

    def _ahead(self, det: Detection, width: int) -> bool:
        """Nesne ego aracin gidecegi koridorda mi?"""
        if det.bev_xy is not None:
            aside = det.bev_xy[0]
        else:
            aside = (det.center[0] - width / 2) / max(det.width, 1.0) * VEHICLE_WIDTH
        return abs(aside) <= self.config.path_half_width_m

    def _estimate(self, det: Detection, history: deque, now: float) -> Motion:
        # Daha eskisi, nesne o zamandan beri hizlanmis olabilecegi icin yaniltir.
        window = [(t, h) for t, h in history if now - t <= self.config.history_seconds]
        still = Motion(det.track_id, det.distance_m, None, None, RiskLevel.NONE, len(window))
        if (len(window) < self.config.min_observations
                or now - window[0][0] < self.config.min_span_s):
            return still

        rate, error = approach([t for t, _ in window], [h for _, h in window], now)
        if not rate == rate:                      # nan
            return still
        if det.distance_m is not None:
            still.closing_speed = rate * det.distance_m
        if rate < 1 / self.config.ttc_max_s or error > self.config.max_uncertainty * rate:
            return still

        ttc = 1 / rate
        level = (RiskLevel.CRITICAL if ttc <= self.config.ttc_critical_s
                 else RiskLevel.WARNING if ttc <= self.config.ttc_warning_s
                 else RiskLevel.NONE)
        return Motion(det.track_id, det.distance_m, still.closing_speed, ttc, level, len(window))

    def _record(self, motion: Motion) -> None:
        self._tracks_seen.add(motion.track_id)
        self._in_path += 1
        if motion.ttc_s is None:
            return
        self._with_ttc += 1
        if motion.level is RiskLevel.CRITICAL:
            self._critical_tracks.add(motion.track_id)
        elif motion.level is RiskLevel.WARNING:
            self._warning_tracks.add(motion.track_id)
        if self._least is None or motion.ttc_s < self._least[0]:
            self._least = (motion.ttc_s, motion.track_id, motion.distance_m)

    def summary(self) -> str:
        """Tum calistirmayi kapsayan ozet."""
        if not self._tracks_seen:
            return "Risk: guzergah koridorunda hicbir iz olusmadi."

        lines = [
            f"Guzergah koridorundaki iz: {len(self._tracks_seen)}",
            f"Koridordaki gozlem       : {self._in_path}",
            f"TTC uretilen gozlem      : {self._with_ttc}  "
            f"(%{self._with_ttc / self._in_path * 100:.0f})",
            f"Uyari veren iz (<{self.config.ttc_warning_s:.0f}s)  : {len(self._warning_tracks)}",
            f"Kritik iz (<{self.config.ttc_critical_s:.0f}s)      : {len(self._critical_tracks)}",
        ]
        if self._least is not None:
            ttc, track_id, distance = self._least
            where = f", {distance:.1f} m" if distance is not None else ""
            lines.append(f"En dusuk TTC             : {ttc:.1f}s  (#{track_id}{where})")
        else:
            # Rakamin ne anlama geldigini okuyucuya birakma.
            lines.append("  -> Hic TTC uretilmedi. Koridorda yaklasan nesne yok ya da "
                         "izler olcum icin fazla kisa.")
        return "\n".join(lines)
