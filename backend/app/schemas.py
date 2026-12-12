from pydantic import BaseModel, Field, field_validator


class UploadResponse(BaseModel):
    document_id: str
    filename: str
    chunks: int


class AskRequest(BaseModel):
    question: str = Field(max_length=1000)
    k: int = Field(default=5, ge=1, le=10)

    @field_validator("question")
    @classmethod
    def question_must_not_be_blank(cls, value: str) -> str:
        value = value.strip()
        if not value:
            raise ValueError("question must not be blank")
        return value


class Source(BaseModel):
    number: int
    page: int
    score: float
    text: str


class AskResponse(BaseModel):
    answer: str
    sources: list[Source]
