from pydantic import BaseModel, Field, SecretStr


class ClientCreateRequest(BaseModel):
    client_id: str = Field(..., min_length=1, max_length=255, description="Keycloak Client ID")
    client_secret: SecretStr = Field(
        ..., min_length=16, max_length=255, description="Client Secret（至少 16 字元；不會出現在回應或日誌）"
    )
