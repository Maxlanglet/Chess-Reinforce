from pydantic import BaseModel, Field


class MCTSConfig(BaseModel):
    c_puct: float = Field(default=1.5, gt=0)
    num_simulations: int = Field(default=300, ge=2)  # 1 would only expand the root: no child visits to choose from
    dirichlet_alpha: float = Field(default=0.3, gt=0)
    dirichlet_epsilon: float = Field(default=0.25, ge=0, le=1)
