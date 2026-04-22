from fastapi import FastAPI
from app.ingestion.parsers.pdf_parsers import PDFParser

app = FastAPI()


@app.get("/")
def read_root():
    parser = PDFParser()
    elements = parser.parse(
        path="/mnt/c/Users/SHAHBAZ/Downloads/FDA_Deficiency_Letter_Sample.pdf", doc_id="doc1")
    return {"Hello": "parsed", "Elements": elements}


@app.get("/health")
def health_check():
    return {"status": "ok"}
