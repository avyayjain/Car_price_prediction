"""Secure Hugging Face Hub artifact bootstrap and SHA-256 cache verification.

Enables inference-only deployment on Streamlit Community Cloud by downloading the four
approved ``.joblib`` model artifacts from a private Hugging Face repository into a local
writable cache (default ``~/.cache/cardekho/models/``) and verifying every binary against
its authoritative SHA-256 checksum before loading.

Local development continues using local ``models/`` files by default whenever present.
Tokens are never hardcoded, cached in exposed objects, logged, or surfaced in errors.
"""

from __future__ import annotations

import os
import re
import shutil
import tempfile
import threading
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv
from huggingface_hub import hf_hub_download
from huggingface_hub.errors import (
    EntryNotFoundError,
    HfHubHTTPError,
    RepositoryNotFoundError,
    RevisionNotFoundError,
)

from cardekho.app_data import (
    EXPECTED_COMPARISON_MODEL_SHA256S,
    EXPECTED_FINAL_MODEL_SHA256,
    assert_non_test_path,
    compute_file_sha256,
    resolve_final_model_path,
    resolve_project_root,
)
from cardekho.logging_config import get_logger

logger = get_logger(__name__)

APPROVED_HF_REPO_ID = "AvyayJain/cardekho-price-intelligence"
DEFAULT_HF_REVISION = "main"
CARDEKHO_MODEL_CACHE_DIR_ENV = "CARDEKHO_MODEL_CACHE_DIR"
DEFAULT_CACHE_REL_DIR = Path(".cache") / "cardekho" / "models"

_TOKEN_PATTERN = re.compile(r"hf_[A-Za-z0-9]{6,}")
_BOOTSTRAP_LOCK = threading.RLock()


class ArtifactBootstrapError(RuntimeError):
    """Raised when remote model download, credentials, or SHA-256 verification fails."""


@dataclass(frozen=True)
class RemoteArtifactSpec:
    """Authoritative filename, destination, and SHA-256 contract for one model binary."""

    model_key: str
    hf_filename: str
    local_rel_path: Path
    expected_sha256: str


REMOTE_ARTIFACT_SPECS: tuple[RemoteArtifactSpec, ...] = (
    RemoteArtifactSpec(
        model_key="xgboost",
        hf_filename="final_model.joblib",
        local_rel_path=Path("models") / "final_model.joblib",
        expected_sha256=EXPECTED_FINAL_MODEL_SHA256,
    ),
    RemoteArtifactSpec(
        model_key="svr",
        hf_filename="svr_rbf.joblib",
        local_rel_path=Path("models") / "comparison" / "svr_rbf.joblib",
        expected_sha256=EXPECTED_COMPARISON_MODEL_SHA256S["svr"],
    ),
    RemoteArtifactSpec(
        model_key="random_forest",
        hf_filename="random_forest.joblib",
        local_rel_path=Path("models") / "comparison" / "random_forest.joblib",
        expected_sha256=EXPECTED_COMPARISON_MODEL_SHA256S["random_forest"],
    ),
    RemoteArtifactSpec(
        model_key="catboost",
        hf_filename="catboost.joblib",
        local_rel_path=Path("models") / "comparison" / "catboost.joblib",
        expected_sha256=EXPECTED_COMPARISON_MODEL_SHA256S["catboost"],
    ),
)


@dataclass(frozen=True)
class BootstrappedArtifactsResult:
    """Verified local or cached filesystem paths for all four approved model binaries."""

    source: str
    repo_id: str | None
    revision: str | None
    cache_dir: Path | None
    final_model_path: Path
    comparison_artifact_paths: dict[str, Path]
    verified_sha256: dict[str, str]


def sanitize_secret_text(message: str, secrets: Sequence[str] = ()) -> str:
    """Redact any secret values or Hugging Face token patterns from diagnostic messages."""
    cleaned = str(message)
    for secret in secrets:
        if secret:
            cleaned = cleaned.replace(secret, "[REDACTED_HF_TOKEN]")
    return _TOKEN_PATTERN.sub("[REDACTED_HF_TOKEN]", cleaned)


def resolve_model_cache_dir(cache_dir_override: Path | str | None = None) -> Path:
    """Return writable persistent cache directory (default ``~/.cache/cardekho/models/``)."""
    explicit_path = False
    if cache_dir_override is not None:
        base = Path(cache_dir_override)
        explicit_path = True
    else:
        env_dir = os.getenv(CARDEKHO_MODEL_CACHE_DIR_ENV)
        if env_dir and env_dir.strip():
            base = Path(env_dir.strip())
            explicit_path = True
        else:
            base = Path.home() / DEFAULT_CACHE_REL_DIR

    resolved = assert_non_test_path(base).expanduser().resolve()
    try:
        resolved.mkdir(parents=True, exist_ok=True)
        return resolved
    except OSError:
        if explicit_path:
            raise
        fallback = (Path(tempfile.gettempdir()) / "cardekho" / "models").resolve()
        fallback.mkdir(parents=True, exist_ok=True)
        return fallback


def _read_streamlit_secret(key: str) -> str | None:
    """Safely read a single key from ``st.secrets`` without failing if secrets are absent."""
    try:
        import streamlit as st

        secrets_obj = getattr(st, "secrets", None)
        if secrets_obj is None:
            return None
        if (
            getattr(secrets_obj, "_secrets", "unset") is None
            and hasattr(secrets_obj, "load_if_toml_exists")
            and not secrets_obj.load_if_toml_exists()
        ):
            return None

        val = secrets_obj.get(key) if hasattr(secrets_obj, "get") else None
        if val is None and key in secrets_obj:
            val = secrets_obj[key]
        if val is None:
            for section in ("huggingface", "secrets"):
                sub = secrets_obj.get(section) if hasattr(secrets_obj, "get") else None
                if isinstance(sub, Mapping) and key in sub:
                    val = sub.get(key)
                    if val is not None:
                        break
        if val is None:
            return None
        text = str(val).strip()
        return text or None
    except Exception:  # noqa: BLE001
        return None


def load_project_dotenv(
    project_root: Path | None = None,
    *,
    dotenv_path_override: Path | None = None,
) -> bool:
    """Load ``.env`` from an explicit project-root path using ``override=False``.

    Resolution never depends on the current working directory. Missing ``.env`` files (such
    as on Streamlit Community Cloud) return ``False`` silently without affecting ``st.secrets``.
    """
    if dotenv_path_override is not None:
        env_path = assert_non_test_path(Path(dotenv_path_override)).resolve()
    else:
        root = resolve_project_root(project_root)
        env_path = assert_non_test_path(root / ".env").resolve()
    if not env_path.is_file():
        return False
    return bool(load_dotenv(dotenv_path=env_path, override=False))


def resolve_hf_credentials(
    project_root: Path | None = None,
    *,
    dotenv_path_override: Path | None = None,
    repo_id_override: str | None = None,
    token_override: str | None = None,
    revision_override: str | None = None,
) -> tuple[str, str, str]:
    """Resolve and validate ``(repo_id, token, revision)``.

    Precedence:
    1. Explicit overrides (if provided programmatically)
    2. Streamlit App Secrets (``st.secrets``) when configured and available
    3. Environment variables
    4. Local project-root ``.env`` values loaded via ``python-dotenv`` (``override=False``)

    Tokens are never included in exceptions or logs.
    """
    load_project_dotenv(project_root, dotenv_path_override=dotenv_path_override)

    raw_repo = (
        repo_id_override
        if repo_id_override is not None
        else (_read_streamlit_secret("HF_REPO_ID") or os.getenv("HF_REPO_ID"))
    )
    repo_id = str(raw_repo).strip() if raw_repo is not None else ""
    if not repo_id:
        raise ArtifactBootstrapError(
            "Missing Hugging Face repository identifier 'HF_REPO_ID'. Configure "
            f'HF_REPO_ID = "{APPROVED_HF_REPO_ID}" in Streamlit App Secrets, environment '
            "variables, or the project-root '.env' file when local model binaries are absent."
        )
    if repo_id != APPROVED_HF_REPO_ID:
        raise ArtifactBootstrapError(
            f"Unsupported HF_REPO_ID '{repo_id}'. Expected approved model repository "
            f"'{APPROVED_HF_REPO_ID}'."
        )

    raw_token = (
        token_override
        if token_override is not None
        else (_read_streamlit_secret("HF_TOKEN") or os.getenv("HF_TOKEN"))
    )
    token = str(raw_token).strip() if raw_token is not None else ""
    if not token:
        raise ArtifactBootstrapError(
            "Missing Hugging Face read credential 'HF_TOKEN'. Configure HF_TOKEN in Streamlit "
            "App Secrets, environment variables, or the project-root '.env' file to download the "
            "private model artifacts."
        )

    raw_rev = (
        revision_override
        if revision_override is not None
        else (_read_streamlit_secret("HF_REVISION") or os.getenv("HF_REVISION"))
    )
    revision = str(raw_rev).strip() if raw_rev is not None and str(raw_rev).strip() else ""
    if not revision:
        revision = DEFAULT_HF_REVISION

    return repo_id, token, revision


def _classify_download_exception(
    exc: Exception,
    *,
    repo_id: str,
    filename: str,
    revision: str,
    token: str,
) -> ArtifactBootstrapError:
    """Map Hugging Face Hub / network exceptions to safe, actionable errors with zero token."""
    safe_detail = sanitize_secret_text(str(exc), secrets=(token,))

    if isinstance(exc, RepositoryNotFoundError):
        return ArtifactBootstrapError(
            f"Hugging Face repository '{repo_id}' was not found or is inaccessible with the "
            f"configured credentials while fetching '{filename}': {safe_detail}"
        )
    if isinstance(exc, RevisionNotFoundError):
        return ArtifactBootstrapError(
            f"Hugging Face revision '{revision}' was not found in '{repo_id}' while fetching "
            f"'{filename}': {safe_detail}"
        )
    if isinstance(exc, EntryNotFoundError):
        return ArtifactBootstrapError(
            f"Required model artifact '{filename}' was not found at the root of Hugging Face "
            f"repository '{repo_id}' (revision '{revision}'): {safe_detail}"
        )
    if isinstance(exc, HfHubHTTPError):
        status = getattr(getattr(exc, "response", None), "status_code", None)
        if status in (401, 403):
            return ArtifactBootstrapError(
                f"Hugging Face authentication/authorization failed (HTTP {status}) while "
                f"downloading '{filename}' from '{repo_id}'. Verify HF_TOKEN has read access "
                "to the private repository."
            )
        if status == 404:
            return ArtifactBootstrapError(
                f"Hugging Face repository or artifact not found (HTTP 404) for '{repo_id}/"
                f"{filename}' at revision '{revision}': {safe_detail}"
            )
        return ArtifactBootstrapError(
            f"Hugging Face HTTP error while downloading '{filename}' from '{repo_id}': "
            f"{safe_detail}"
        )

    return ArtifactBootstrapError(
        f"Network or download error while fetching '{filename}' from Hugging Face repository "
        f"'{repo_id}' (revision '{revision}'): {safe_detail}"
    )


def _download_and_verify_single_artifact(
    spec: RemoteArtifactSpec,
    *,
    cache_dir: Path,
    repo_id: str,
    token: str,
    revision: str,
) -> Path:
    """Download one artifact via ``hf_hub_download``, verify SHA-256, and commit into cache."""
    target_path = assert_non_test_path(cache_dir / spec.hf_filename).resolve()

    with tempfile.TemporaryDirectory(dir=cache_dir, prefix=f".dl_{spec.model_key}_") as tmp_dir_str:
        staging_dir = Path(tmp_dir_str)
        try:
            downloaded_raw = hf_hub_download(
                repo_id=repo_id,
                filename=spec.hf_filename,
                revision=revision,
                token=token,
                local_dir=str(staging_dir),
                force_download=True,
            )
        except Exception as exc:  # noqa: BLE001
            raise _classify_download_exception(
                exc,
                repo_id=repo_id,
                filename=spec.hf_filename,
                revision=revision,
                token=token,
            ) from exc

        downloaded_path = assert_non_test_path(Path(downloaded_raw)).resolve()
        if not downloaded_path.is_file():
            raise ArtifactBootstrapError(
                f"hf_hub_download returned missing file path for '{spec.hf_filename}': "
                f"{downloaded_path}"
            )

        actual_sha = compute_file_sha256(downloaded_path)
        if actual_sha != spec.expected_sha256:
            raise ArtifactBootstrapError(
                f"Downloaded artifact '{spec.hf_filename}' failed SHA-256 verification: "
                f"got {actual_sha}, expected {spec.expected_sha256}."
            )

        partial_target = cache_dir / f".{spec.hf_filename}.partial"
        try:
            shutil.copyfile(downloaded_path, partial_target)
            partial_sha = compute_file_sha256(partial_target)
            if partial_sha != spec.expected_sha256:
                raise ArtifactBootstrapError(
                    f"Staged cache copy of '{spec.hf_filename}' failed SHA-256 verification."
                )
            os.replace(partial_target, target_path)
        finally:
            if partial_target.exists():
                partial_target.unlink(missing_ok=True)

    final_sha = compute_file_sha256(target_path)
    if final_sha != spec.expected_sha256:
        target_path.unlink(missing_ok=True)
        raise ArtifactBootstrapError(
            f"Cached artifact '{spec.hf_filename}' failed post-write SHA-256 verification."
        )
    return target_path


def ensure_all_model_artifacts(
    project_root: Path | None = None,
    *,
    cache_dir: Path | str | None = None,
    final_model_path_override: Path | None = None,
    repo_id_override: str | None = None,
    token_override: str | None = None,
    revision_override: str | None = None,
) -> BootstrappedArtifactsResult:
    """Resolve and SHA-256 verify all four approved model binaries (local dev or HF cache).

    - Preserves local development workflow: if all four binaries exist locally in the repo
      (or via ``CARDEKHO_MODEL_PATH`` for the final model) and match approved SHA-256
      checksums, returns them directly without requiring Hugging Face secrets or network.
    - When local binaries are absent (such as Streamlit Community Cloud), checks
      ``~/.cache/cardekho/models/`` (re-verifying SHA-256 before reuse and discarding invalid
      cached copies) and downloads any missing artifacts from the private Hugging Face
      repository using ``HF_REPO_ID`` and ``HF_TOKEN``.
    - Refuses partial availability: all four models must exist and pass SHA-256 checks.
    """
    with _BOOTSTRAP_LOCK:
        root = resolve_project_root(project_root)

        local_candidates: dict[str, Path] = {}
        for spec in REMOTE_ARTIFACT_SPECS:
            if spec.model_key == "xgboost":
                local_candidates[spec.model_key] = resolve_final_model_path(
                    root,
                    model_path_override=final_model_path_override,
                )
            else:
                local_candidates[spec.model_key] = assert_non_test_path(
                    root / spec.local_rel_path
                ).resolve()

        resolved_paths: dict[str, Path] = {}
        verified_hashes: dict[str, str] = {}
        missing_locally: list[RemoteArtifactSpec] = []

        for spec in REMOTE_ARTIFACT_SPECS:
            candidate = local_candidates[spec.model_key]
            if candidate.is_file():
                sha = compute_file_sha256(candidate)
                if sha != spec.expected_sha256:
                    raise ArtifactBootstrapError(
                        f"Local artifact '{candidate.name}' failed SHA-256 verification: "
                        f"got {sha}, expected {spec.expected_sha256}."
                    )
                resolved_paths[spec.model_key] = candidate
                verified_hashes[spec.model_key] = sha
            else:
                missing_locally.append(spec)

        if not missing_locally:
            return BootstrappedArtifactsResult(
                source="local",
                repo_id=None,
                revision=None,
                cache_dir=None,
                final_model_path=resolved_paths["xgboost"],
                comparison_artifact_paths={
                    k: resolved_paths[k] for k in ("svr", "random_forest", "catboost")
                },
                verified_sha256=verified_hashes,
            )

        resolved_cache_dir = resolve_model_cache_dir(cache_dir)
        still_missing: list[RemoteArtifactSpec] = []
        for spec in missing_locally:
            cached_path = assert_non_test_path(resolved_cache_dir / spec.hf_filename).resolve()
            if cached_path.is_file():
                cached_sha = compute_file_sha256(cached_path)
                if cached_sha == spec.expected_sha256:
                    logger.info(
                        "Reusing SHA-256 verified cached artifact '%s' (%s...).",
                        spec.hf_filename,
                        cached_sha[:12],
                    )
                    resolved_paths[spec.model_key] = cached_path
                    verified_hashes[spec.model_key] = cached_sha
                    continue
                logger.warning(
                    "Discarding corrupted cached artifact '%s' (SHA-256 %s != %s).",
                    spec.hf_filename,
                    cached_sha[:12],
                    spec.expected_sha256[:12],
                )
                cached_path.unlink(missing_ok=True)
            still_missing.append(spec)

        used_repo_id: str | None = None
        used_revision: str | None = None
        if still_missing:
            repo_id, token, revision = resolve_hf_credentials(
                project_root=root,
                repo_id_override=repo_id_override,
                token_override=token_override,
                revision_override=revision_override,
            )
            used_repo_id = repo_id
            used_revision = revision
            for spec in still_missing:
                logger.info(
                    "Downloading '%s' from Hugging Face '%s' (revision '%s').",
                    spec.hf_filename,
                    repo_id,
                    revision,
                )
                verified_path = _download_and_verify_single_artifact(
                    spec,
                    cache_dir=resolved_cache_dir,
                    repo_id=repo_id,
                    token=token,
                    revision=revision,
                )
                resolved_paths[spec.model_key] = verified_path
                verified_hashes[spec.model_key] = spec.expected_sha256

        # Final all-four verification gate before returning
        for spec in REMOTE_ARTIFACT_SPECS:
            final_path = resolved_paths.get(spec.model_key)
            if final_path is None or not final_path.is_file():
                raise ArtifactBootstrapError(
                    f"Required model artifact '{spec.hf_filename}' is unavailable after bootstrap."
                )
            if compute_file_sha256(final_path) != spec.expected_sha256:
                raise ArtifactBootstrapError(
                    f"Post-bootstrap SHA-256 verification failed for '{spec.hf_filename}'."
                )

        return BootstrappedArtifactsResult(
            source="huggingface_cache",
            repo_id=used_repo_id,
            revision=used_revision,
            cache_dir=resolved_cache_dir,
            final_model_path=resolved_paths["xgboost"],
            comparison_artifact_paths={
                k: resolved_paths[k] for k in ("svr", "random_forest", "catboost")
            },
            verified_sha256=verified_hashes,
        )
