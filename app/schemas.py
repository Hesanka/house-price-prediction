"""Request / response contract for the prediction API (mirrors the training data contract)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class HouseFeatures(BaseModel):
    model_config = ConfigDict(extra="forbid")

    district: Literal["colombo", "gampaha", "kalutara"]
    sub_location: str = Field(min_length=2, max_length=60, examples=["maharagama"])
    house_sqft: float = Field(ge=300, le=15000, examples=[1800])
    land_perches: float = Field(ge=1.5, le=200, examples=[10])
    bedrooms: int = Field(ge=1, le=10, examples=[3])
    bathrooms: int = Field(ge=1, le=10, examples=[2])
    storeys: int = Field(default=0, ge=0, le=3, description="0 = not stated")
    is_brand_new: bool = False
    is_luxury: bool = False
    is_furnished: bool = False


class Contribution(BaseModel):
    feature: str
    value: str
    effect_pct: float  # multiplicative effect on price, in %


class PredictionResponse(BaseModel):
    request_id: str
    model_version: str
    predicted_price_lkr: float
    price_range_lkr: tuple[float, float]
    price_per_sqft_lkr: float
    lvi_period: str
    location_known: bool
    top_factors: list[Contribution]


class Feedback(BaseModel):
    model_config = ConfigDict(extra="forbid")

    request_id: str
    actual_price_lkr: float = Field(gt=0)
