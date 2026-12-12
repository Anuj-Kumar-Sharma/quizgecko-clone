
import base64
from pathlib import Path
from typing import Literal

from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field
from pypdf import PdfReader
from pypdf.errors import PyPdfError

from quizgecko.core.config import settings
from quizgecko.core.llm import TEXT_OUTPUT, get_chat_model, require_model

# How OpenRouter turns a PDF into model input:
#   "mistral-ocr"   OCR, for scanned pages (paid per page)
#   "native"        the model reads the file itself (charged as input tokens)
#   "cloudflare-ai" converts embedded text to Markdown (free, not for scans)
PDFEngine = Literal["mistral-ocr", "native", "cloudflare-ai"]

DEFAULT_PDF_PROMPT = (
    "Write out the text of this document faithfully, keeping its headings. "
    "Do not add information that is not in the document."
)

# One human message with two parts: the instruction and the file.
PDF_PROMPT = ChatPromptTemplate.from_messages(
    [
        (
            "human",
            [
                {"type": "text", "text": "{prompt}"},
                {
                    "type": "file",
                    "base64": "{pdf_base64}",
                    "mime_type": "application/pdf",
                    "filename": "{filename}",
                },
            ],
        )
    ]
)

class PageText(BaseModel):
    page_number: int  # starts at 1
    text: str


class PDFDocument(BaseModel):
    title: str
    pages: list[PageText]
    metadata: dict = Field(default_factory=dict)

    @property
    def text(self) -> str:
        return "\n\n".join(page.text for page in self.pages if page.text)


def _check_pdf_path(path: str | Path) -> Path:
    path = Path(path)
    if path.suffix.lower() != ".pdf":
        raise ValueError(f"Not a PDF file: {path.name}")
    if not path.is_file():
        raise FileNotFoundError(f"PDF not found: {path}")
    return path


def extract_pdf_text(path: str | Path) -> PDFDocument:
    """Extract embedded text from a PDF, page by page. No model is called."""
    path = _check_pdf_path(path)

    try:
        reader = PdfReader(path)
        pages = [
            PageText(page_number=number, text=(page.extract_text() or "").strip())
            for number, page in enumerate(reader.pages, start=1)
        ]
    except PyPdfError as error:
        raise ValueError(f"Could not read {path.name}: {error}") from error

    if not any(page.text for page in pages):
        raise ValueError(
            f"No embedded text found in {path.name}. It is probably a scanned PDF, "
            "which needs OCR: use read_pdf_with_model()."
        )

    return PDFDocument(
        title=path.stem,
        pages=pages,
        metadata={
            "filename": path.name,
            "page_count": len(pages),
            "extraction_method": "pypdf",
            # These pages may be scans or pictures: their content is missing.
            "pages_without_text": [p.page_number for p in pages if not p.text],
        },
    )



def read_pdf_with_model(
    path: str | Path,
    prompt: str = DEFAULT_PDF_PROMPT,
    engine: PDFEngine = "mistral-ocr",
) -> str:
   
    path = _check_pdf_path(path)
    model = require_model(settings.openrouter_vision_model, "OPENROUTER_VISION_MODEL")
    encoded = base64.b64encode(path.read_bytes()).decode("ascii")

    # "plugins" is an OpenRouter option that chooses how the PDF is processed.
    llm = get_chat_model(model, plugins=
                         [{"id": "file-parser", 
                           "pdf": {"engine": engine}}]
                         )

    chain = PDF_PROMPT | llm | TEXT_OUTPUT
    return chain.invoke({"prompt": prompt, "pdf_base64": encoded, "filename": path.name})
