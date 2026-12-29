"""The run report: per-check results, phase timings, the RTO, and the all-passed verdict.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any


@dataclass
class CheckResult:
    name: str            # one of the five AC2 verifications
    passed: bool
    detail: str          # counts/uuids/statuses only — never record content or credentials
    seconds: float = 0.0
    configured: bool = True   # False when the store this check needs was not in the environment

# checks that compare restored data with the baseline; service_health alone proves no restore
DATA_CHECKS = frozenset({"identity_boundaries", "indexes", "privacy_audit", "sample_audio", "asset_files"})


def verdict(checks: list[CheckResult], baseline_errors: list[str]) -> bool:
    """A pass needs every check that ran to pass, at least one data check among them, and every
    baseline leg reached: incomplete is never a pass."""
    considered = [c for c in checks if c.configured]
    return (any(c.name in DATA_CHECKS for c in considered) and all(c.passed for c in considered)
            and not baseline_errors)


@dataclass
class RunReport:
    started: float
    phases: dict[str, float] = field(default_factory=dict)   # phase -> wall-clock seconds
    checks: list[CheckResult] = field(default_factory=list)
    modules: list[str] = field(default_factory=list)
    baseline_errors: list[str] = field(default_factory=list)  # legs that could not be reached
    baseline_start: float | None = None     # an earlier invocation's baseline -- the RTO spans from it
    baseline_frozen: bool | None = None     # all: was the write-freeze on from baseline through backup
    restore_start: float | None = None      # when build.py --restore began, this run or an earlier one
    backups_used: list[dict[str, Any]] = field(default_factory=list)   # what that restore read
    restore_seconds: float | None = None    # an earlier run's restore duration (a standalone verify)

    @property
    def rpo_seconds(self) -> float | None:
        """AC3's RPO input: the age of the oldest archive restored, at the restore start."""
        ages = [b["age_seconds"] for b in self.backups_used if b.get("age_seconds") is not None]
        return max(ages) if ages else None

    @property
    def rto_seconds(self) -> float | None:
        """AC3's RTO input: restore start -> verify done. In a real recovery the backup already
        exists, so the baseline and the backup are not part of it. None without a known restore.
        A standalone verify adds its own time to the earlier restore's duration, not the wait between."""
        if self.restore_seconds is not None:
            return self.restore_seconds + self.phases.get("verify", 0.0)
        return time.time() - self.restore_start if self.restore_start else None

    @property
    def total_seconds(self) -> float:
        """The whole rehearsal: baseline start (this run's or the reused one) -> verify done."""
        return time.time() - (self.baseline_start or self.started)

    def to_json(self) -> dict[str, Any]:
        j = {
            "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(self.started)),
            # null when the verify phase never ran -- a number here would describe a
            # restore that did not happen (AC3's input must not be fabricated)
            "rto_seconds": (round(self.rto_seconds, 1)
                            if "verify" in self.phases and self.rto_seconds is not None else None),
            "total_seconds": round(self.total_seconds, 1) if "verify" in self.phases else None,
            "phases": {k: round(v, 1) for k, v in self.phases.items()},
            "modules": self.modules,
            "checks": [{"name": c.name, "passed": c.passed, "configured": c.configured,
                        "detail": c.detail, "seconds": round(c.seconds, 1)} for c in self.checks],
            # a check whose store was not configured is skipped, not a failure; all_passed
            # reflects only the checks that actually ran -- and a baseline leg that could not
            # be reached means the verification was incomplete, which is never a pass
            # a phase that ran no checks has no verdict to give -- null, not false, so the
            # durable record cannot contradict its own exit code
            "all_passed": verdict(self.checks, self.baseline_errors) if self.checks else None,
        }
        if self.baseline_errors:
            j["baseline_errors"] = self.baseline_errors
        if self.baseline_frozen is not None:
            j["baseline_frozen"] = self.baseline_frozen
        if self.backups_used:
            j["backups_used"] = self.backups_used
            j["rpo_seconds"] = self.rpo_seconds
        if self.restore_start:
            j["restore_start_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(self.restore_start))
        if self.baseline_start:
            j["baseline_start_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(self.baseline_start))
        return j
