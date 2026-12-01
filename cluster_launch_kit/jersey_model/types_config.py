from typing import TypedDict, List, Optional, Any

class BBoxPitch(TypedDict):
    x_bottom_middle: float
    y_bottom_middle: float

class BBoxImage(TypedDict):
    x: float
    y: float
    w: float
    h: float

class Attributes(TypedDict):
    role: str
    jersey: Optional[str]
    team: Optional[str]

class Prediction(TypedDict, total=False):
    track_id: int
    image_id: str
    video_id: str
    frame: int
    bbox_pitch: BBoxPitch
    bbox_image: BBoxImage
    attributes: Attributes

class TrackingData(TypedDict):
    predictions: List[Prediction]