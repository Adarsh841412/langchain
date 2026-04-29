# * structured output 
from pydantic import BaseModel,Field

class Movie(BaseModel):
    """A movie with details."""
    title: list[str] = Field(description="The title of the movie")
    year: list[int] = Field(description="The year the movie was released")
    director: list[str ]= Field(description="The director of the movie")
    rating: list[float] = Field(description="The movie's rating out of 10")
    describe:list[str]=Field(...,description="Describe in detail")
