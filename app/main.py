from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import JSONResponse
from typing import List
from langchain_groq import ChatGroq
from langchain_openai import ChatOpenAI
import os
from pathlib import Path
from .services.invoice_processor import InvoiceProcessor
from .services.gemini_invoice_extractor import GeminiInvoiceExtractor
from dotenv import load_dotenv

# Load environment variables from the app/.env file
load_dotenv(os.path.join(os.path.dirname(__file__), '.env'))

import logging
import traceback

logging.basicConfig(
    level=logging.DEBUG,
    format="%(asctime)s [%(levelname)s] %(message)s",
    handlers=[logging.StreamHandler()]
)

# Only set OPENAI_API_KEY if it exists in environment
openai_key = os.getenv('OPENAI_API_KEY')
if openai_key:
    os.environ['OPENAI_API_KEY'] = openai_key

llm = ChatGroq(model="gemma2-9b-it", groq_api_key=os.getenv('GROQ_API_KEY'))
#llm = ChatGroq(model="llama-3.1-70b-versatile", groq_api_key=os.getenv('GROQ_API_KEY'))
#llm = ChatOpenAI(model="gpt-4o-mini", openai_api_key=os.getenv('OPENAI_API_KEY'))
app = FastAPI()

UPLOAD_DIR = Path("uploads")
UPLOAD_DIR.mkdir(exist_ok=True)

def chunk_text(text, max_tokens=5000):
    """
    Splits text into chunks of roughly max_tokens words (very rough).
    Adjust max_tokens based on LLM context size.
    """
    words = text.split()
    for i in range(0, len(words), max_tokens):
        yield " ".join(words[i:i + max_tokens])


@app.post("/extract-ocr")
async def extract_ocr(files: List[UploadFile] = File(...)):
    try:
        result_summary = []

        for file in files:
            file_name = file.filename
            pdf_bytes = await file.read()

            # Step 1: OCR
            processor = InvoiceProcessor()
            page_texts = processor.extract_text_from_pdf_bytes(pdf_bytes, filename=file_name)

            # Step 2: Chunking large OCR output
            all_chunks = []
            for page_text in page_texts:
                for chunk in chunk_text(page_text, max_tokens=5000):  # adjust if needed
                    all_chunks.append(chunk)

            # Step 3: Run Invoice Mapping for each chunk
            extractor = GeminiInvoiceExtractor(llm="llama-3.1-70b-versatile")  # use Groq model
            output_files = []
            for idx, chunk in enumerate(all_chunks):
                output_files.extend(extractor.ocr_to_yaml_text([chunk]))

            result_summary.append({
                "pdf_file": file.filename,
                "mapped_output_files": output_files
            })

        return JSONResponse(content={
            "message": "OCR and invoice mapping completed for all files.",
            "results": result_summary
        })

    except Exception as e:
        logging.error(f"Error during processing: {str(e)}")
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Error during processing: {str(e)}")

from pathlib import Path

def process_existing_uploads():
    result_summary = []
    processor = InvoiceProcessor()
    logging.info("Initialized InvoiceProcessor")
    
    extractor = GeminiInvoiceExtractor(llm=llm)  # Use Groq model for extraction
    logging.info("Initialized GeminiInvoiceExtractor")

    for file_path in UPLOAD_DIR.glob("*"):  # All files in uploads/
        if file_path.is_file():
            file_name = file_path.name
            logging.info(f"Processing file: {file_name}")

            with open(file_path, "rb") as f:
                pdf_bytes = f.read()

            # Step 1: OCR
            page_texts = processor.extract_text_from_pdf_bytes(pdf_bytes, filename=file_name)

            # Limit to first 10 pages for testing
            page_texts = page_texts[:5]

            # Step 2: Invoice Mapping
            output_files = extractor.ocr_to_yaml_text(page_texts)

            result_summary.append({
                "pdf_file": file_name,
                "mapped_output_files": output_files
            })

    return result_summary

@app.get("/")
async def root():
    return {"message": "API is running"}

@app.post("/process-existing")
async def process_existing():
    try:
        results = process_existing_uploads()
        return JSONResponse(content={
            "message": "Processing completed for existing uploads.",
            "results": results
        })
    except Exception as e:
        logging.error(f"Error during processing: {str(e)}")
        traceback.print_exc()
        raise HTTPException(status_code=500, detail=f"Error during processing: {str(e)}")
