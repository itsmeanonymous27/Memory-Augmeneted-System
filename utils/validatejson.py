from pydantic import BaseModel, ConfigDict, Field, RootModel
from typing import List


class DayPlan(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)

    days: int = Field(ge=1)
    current_city: str
    transportation: str
    breakfast: str
    attraction: str
    lunch: str
    dinner: str
    accommodation: str
    event: str
    point_of_interest_list: str


class TravelPlan(RootModel[List[DayPlan]]):
    pass

