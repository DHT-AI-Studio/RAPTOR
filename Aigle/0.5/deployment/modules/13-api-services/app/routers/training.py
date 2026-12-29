"""
Proxy router that forwards training API requests
to remote service: raptor-training-service:8009 (settings.training_service_url)
"""

from typing import Any

import httpx
from fastapi import (
    APIRouter,
    Body,
    Depends,
    HTTPException,
    Path,
    Query,
    Request,
    status,
)
from pydantic import BaseModel, Field

from app.api.dependencies import get_current_user
from app.core.config import get_settings
from app.core.problem import proxy_json_response
from app.core.rate_limiter import check_hourly_quota

router = APIRouter(tags=["Training Proxy"])

TRAINING_ADMIN_ROLE = "training-admin"


def _is_training_admin(payload: dict[str, Any]) -> bool:
    roles = (payload.get("realm_access") or {}).get("roles", [])
    return TRAINING_ADMIN_ROLE in roles


def _resolve_branch_id(current_user: dict[str, Any], target_branch_id: str | None) -> str:
    """The caller's own branch_id, unless they hold training-admin and asked to
    act on someone else's -- e.g. clearing a stuck job for a teammate who's
    unreachable. Same role-check-before-forwarding pattern as guardrail.py's
    require_guardrail_admin, scoped per-call here instead of router-wide since
    the plain self-service path must stay open to every caller."""
    if target_branch_id is None:
        return current_user["sub"]
    if not _is_training_admin(current_user):
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="Requires the training-admin role to act on another branch_id",
        )
    return target_branch_id


async def _check_submit_quota(request: Request, user_id: str) -> None:
    """BF05-7 / VIE01-432: an hourly per-user budget on training submits (each job holds a GPU).
    Open to every user like the rest of /training; only the number of submits is limited. Called
    from the handler, not as a dependency: FastAPI runs dependencies even when the body fails
    validation, and a 422 must not use up the budget."""
    redis = getattr(request.app.state, "redis_client", None)
    if redis is not None:
        await check_hourly_quota(redis, "training_submit", user_id,
                                 get_settings().training_submits_per_user_per_hour)


# --- Models ---

class DatasetConfig(BaseModel):
    cache_dir: str | None = "tmp/datasets/rajpurkar_squad_v2"
    column_mapping: dict[str, str]
    dataset_name_or_path: str
    max_length: int = 2048
    train_size: int = 100
    train_split_name: str = "train"
    val_size: int = 50


class TrainingConfig(BaseModel):
    model_config = {'protected_namespaces': ()}
    experiment_name: str
    model_name_or_path: str
    batch_size: int = 1
    learning_rate: float = 2e-5
    max_epochs: int = 3
    gradient_accumulation_steps: int = 4
    logging_steps: int = 5
    warmup_steps: int = 100
    weight_decay: float = 0.01

    deepspeed_config: dict[str, Any] | None = None
    lora_config: dict[str, Any] | None = None
    quantization_config: dict[str, Any] | None = None

    use_bfloat16: bool | None = True
    use_flash_attn: bool | None = False
    use_8bit_adamw: bool | None = False

    adam_beta1: float | None = 0.9
    adam_beta2: float | None = 0.999
    adam_epsilon: float | None = 1e-8

    val_check_interval: float | None = 0.5


class TrainingJobSubmitRequest(BaseModel):
    dataset_config: DatasetConfig
    training_config: TrainingConfig

    task_type: str = Field(..., example="instruction")
    select_multiple_gpus: bool = False
    vram_budget_gb: int = 5


class JobStatusResponse(BaseModel):
    model_config = {'protected_namespaces': ()}
    job_id: str
    gpu_id: int | list[int] | None = None
    status: str
    config: dict | None = None
    start_time: str | None = None
    end_time: str | None = None
    metrics: dict | None = None
    model_path: str | None = None


# --- Core Proxy Function ---

async def forward_request(request: Request, path: str, branch_id: str):
    """Module 16 has no session/JWT verification of its own, so it trusts
    X-Branch-ID only when paired with X-Internal-Token (see training_internal_token
    in config.py). Both are set here from the already-verified caller, never from
    whatever the client itself sent -- stripping any client-supplied copies first
    is what makes those two headers trustworthy on Module 16's side. (Also already
    covered by IngressHeaderStripMiddleware at the gateway's ingress; stripped again
    here so this function is correct even called outside that middleware stack.)"""
    settings = get_settings()
    url = f"{settings.training_service_url}{path}"

    headers = {
        key: value for key, value in request.headers.items()
        if key.lower() not in ("host", "x-branch-id", "x-internal-token")
    }
    headers["X-Branch-ID"] = branch_id
    headers["X-Internal-Token"] = settings.training_internal_token
    # target_branch_id is this gateway's own admin-override param (see
    # _resolve_branch_id) -- module 16 has never heard of it.
    params = {k: v for k, v in request.query_params.multi_items() if k != "target_branch_id"}

    async with httpx.AsyncClient(timeout=60.0) as client:
        body = await request.body()
        response = await client.request(
            method=request.method,
            url=url,
            headers=headers,
            params=params,
            content=body
        )

    # Failures: a service error becomes a problem document (body logged, not returned); an
    # unreachable or timed-out service propagates to the gateway's 503/504 handler.
    return proxy_json_response(request, response)


# --- Proxy Endpoints ---

@router.post(
    "/submit",
    response_model=JobStatusResponse,
    summary="Submit a training job",
    description="Submit a new AI model fine-tuning job by specifying the dataset, model path, and training parameters. "
                "Each user may submit a limited number of jobs per hour; over that the gateway returns 429 with `Retry-After`."
)
async def submit_proxy(
    payload: TrainingJobSubmitRequest = Body(
        ...,
        example={
            "dataset_config": {
                "cache_dir": "tmp/datasets/rajpurkar_squad_v2",
                "column_mapping": {
                    "context": "context",
                    "input": "instruction",
                    "messages": "messages",
                    "output": "output",
                    "text": "text"
                },
                "dataset_name_or_path": "rajpurkar/squad_v2",
                "max_length": 2048,
                "train_size": 100,
                "train_split_name": "train",
                "val_size": 50
            },
            "select_multiple_gpus": False,
            "task_type": "instruction",
            "training_config": {
                "experiment_name": "squad_finetune",
                "model_name_or_path": "tmp/models/google_gemma-3-270m-it",
                "batch_size": 1,
                "learning_rate": 2e-5,
                "max_epochs": 3,
                "gradient_accumulation_steps": 4,
                "logging_steps": 5,
                "warmup_steps": 100,
                "weight_decay": 0.01
            },
            "vram_budget_gb": 5
        }
    ),
    request: Request = None,
    current_user: dict[str, Any] = Depends(get_current_user),
):
    """Submit a new AI training job (Proxy)."""
    await _check_submit_quota(request, current_user["sub"])
    return await forward_request(request, "/submit", current_user["sub"])


@router.api_route(
    "/status/{job_id}",
    methods=["GET"],
    summary="Get training job status",
    description="Returns the current status, progress metrics, and model output path for the specified job. Status values: `queued` / `running` / `completed` / `failed` / `cancelled`.",
)
async def status_proxy(
    job_id: str, request: Request,
    target_branch_id: str | None = Query(
        None, description="training-admin only: check another branch's job instead of your own"
    ),
    current_user: dict[str, Any] = Depends(get_current_user),
):
    return await forward_request(request, f"/status/{job_id}", _resolve_branch_id(current_user, target_branch_id))


@router.get(
    "/list",
    response_model=list[JobStatusResponse],
    summary="List training jobs",
    description="List the caller's own submitted training jobs, optionally filtered by status."
)
async def list_proxy(
    status: str | None = Query(
        None,
        description="Filter by status: `queued` / `running` / `completed` / `failed` / `cancelled`",
        example="running"
    ),
    target_branch_id: str | None = Query(
        None, description="training-admin only: list another branch's jobs instead of your own"
    ),
    request: Request = None,
    current_user: dict[str, Any] = Depends(get_current_user),
):
    """Proxy endpoint for listing the caller's own training jobs."""
    return await forward_request(request, "/list", _resolve_branch_id(current_user, target_branch_id))


@router.api_route(
    "/cancel/{job_id}",
    methods=["POST"],
    summary="Cancel a training job",
    description="Abort a running or queued training job. Completed or failed jobs cannot be cancelled.",
)
async def cancel_proxy(
    job_id: str, request: Request,
    target_branch_id: str | None = Query(
        None, description="training-admin only: cancel another branch's job instead of your own"
    ),
    current_user: dict[str, Any] = Depends(get_current_user),
):
    return await forward_request(request, f"/cancel/{job_id}", _resolve_branch_id(current_user, target_branch_id))


@router.delete(
    "/delete/{job_id}",
    summary="Delete a training job",
    description="""
Delete the job record and clean up associated files (logs and checkpoints).

- Set `force=true` to delete a job that is still running or queued.
- **This operation cannot be undone.**
"""
)
async def delete_proxy(
    job_id: str = Path(..., description="ID of the job to delete"),
    force: bool = Query(
        False,
        description="Force delete even if the job is still running or queued",
        example=True
    ),
    target_branch_id: str | None = Query(
        None, description="training-admin only: delete another branch's job instead of your own"
    ),
    request: Request = None,
    current_user: dict[str, Any] = Depends(get_current_user),
):
    """Proxy endpoint for deleting training jobs."""
    return await forward_request(request, f"/delete/{job_id}", _resolve_branch_id(current_user, target_branch_id))
