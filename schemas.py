from pydantic import BaseModel

class TrafficInput(BaseModel):
    duration: int
    src_bytes: int
    dst_bytes: int
    count: int
    srv_count: int
    dst_host_count: int
    dst_host_srv_count: int
    serror_rate: float
    rerror_rate: float
    same_srv_rate: float
    diff_srv_rate: float
    logged_in: int

    protocol_type: str
    service: str
    flag: str