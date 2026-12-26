"""Runtime settings. Every value can be overridden with a ``WG_*`` environment variable."""

from pathlib import Path

from pydantic import SecretStr
from pydantic_settings import BaseSettings, SettingsConfigDict

KNOWN_CLASSES: tuple[str, ...] = (
    "Center",
    "Donut",
    "Edge-Loc",
    "Edge-Ring",
    "Loc",
    "Scratch",
    "none",
)
ZERO_DAY_CLASSES: tuple[str, ...] = ("Near-full", "Random")
DETECTION_MODULES: frozenset[str] = frozenset({"INSP", "METRO", "TEST"})
MAP_SIZE = 64
SENSOR_DIM = 48
TZ = "Asia/Seoul"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="WG_", env_file=".env", extra="ignore")

    root: Path = Path(__file__).resolve().parents[1]
    seed: int = 2026
    llm_provider: str = "rule"  # rule | openai | anthropic | local
    llm_model: str = ""
    llm_api_key: SecretStr | None = None
    llm_base_url: str = ""
    approval_secret: SecretStr | None = None
    embed_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    max_loops: int = 4

    @property
    def raw_dir(self) -> Path:
        return self.root / "data" / "raw"

    @property
    def sop_path(self) -> Path:
        return self.root / "data" / "sop" / "fab_8d_manuals.json"

    @property
    def processed_dir(self) -> Path:
        return self.root / "data" / "processed"

    @property
    def artifacts_dir(self) -> Path:
        return self.root / "artifacts"

    @property
    def configs_dir(self) -> Path:
        return self.root / "configs"

    @property
    def eval_dir(self) -> Path:
        return self.root / "eval_sets"

    @property
    def reports_dir(self) -> Path:
        return self.root / "reports"
