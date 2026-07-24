from dataclasses import dataclass

@dataclass
class Image:
    path: str
    class_int: int
    class_str: str