from pydantic import BaseModel, Field

class TrafficObservation(BaseModel):
    ns_queue: int = Field(..., description="North-South queue length")
    ew_queue: int = Field(..., description="East-West queue length")
    ns_emergency: bool = Field(..., description="Emergency vehicle in North-South")
    ew_emergency: bool = Field(..., description="Emergency vehicle in East-West")

class TrafficAction(BaseModel):
    # 0 = green light N-S, 1 = green light E-W
    direction: int = Field(..., ge=0, le=1, description="0 for NS green, 1 for EW green")

class TrafficReward(BaseModel):
    reward: float = Field(..., description="Reward for the step")