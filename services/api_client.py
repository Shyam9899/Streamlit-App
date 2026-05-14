"""
api_client.py

Centralised HTTP client for all communication with the FastAPI backend.
Every route or component that needs backend data should call functions
from this module — never issue raw HTTP requests from UI code.
"""

import os

import requests
from dotenv import load_dotenv

load_dotenv()

# Backend base URL — override via BACKEND_URL environment variable.
BACKEND_URL: str = os.getenv("BACKEND_URL", "http://localhost:8000")

# Default timeout (seconds) for quick requests.
_TIMEOUT: int = 10

# Extended timeout for upload + indexing pipeline (PDF extraction + embeddings).
_UPLOAD_TIMEOUT: int = 120


def check_backend_connection() -> dict:
    """
    Call the FastAPI /health endpoint and return a structured result.

    Returns:
        dict with keys:
            - connected (bool): True if the backend responded with status "ok".
            - message (str): Human-readable status description.
    """
    url = f"{BACKEND_URL}/health"
    try:
        response = requests.get(url, timeout=_TIMEOUT)
        response.raise_for_status()

        payload = response.json()
        if payload.get("status") == "ok":
            return {"connected": True, "message": "Connected to backend successfully."}

        # Backend responded but with an unexpected body.
        return {
            "connected": False,
            "message": f"Unexpected response from backend: {payload}",
        }

    except requests.exceptions.ConnectionError:
        return {
            "connected": False,
            "message": f"Connection failed — backend unreachable at {BACKEND_URL}.",
        }
    except requests.exceptions.Timeout:
        return {
            "connected": False,
            "message": f"Connection timed out after {_TIMEOUT}s.",
        }
    except requests.exceptions.HTTPError as exc:
        return {
            "connected": False,
            "message": f"Backend returned an error: {exc.response.status_code}.",
        }
    except Exception as exc:  # noqa: BLE001
        return {"connected": False, "message": f"Unexpected error: {exc}"}


def upload_pdf(file) -> dict:
    """
    Send a PDF file to the FastAPI /upload endpoint for ingestion and indexing.

    Args:
        file: A Streamlit UploadedFile object (has .name, .read(), .type).

    Returns:
        dict with keys:
            - success (bool): True if the backend indexed the file successfully.
            - message (str): Human-readable result description.
            - filename (str | None): Name of the processed file.
            - total_chunks (int | None): Total chunks extracted from the PDF.
            - indexed_chunks (int | None): Chunks successfully stored in ChromaDB.
    """
    url = f"{BACKEND_URL}/upload"

    _failure = lambda msg: {  # noqa: E731
        "success": False,
        "message": msg,
        "filename": None,
        "total_chunks": None,
        "indexed_chunks": None,
    }

    try:
        # Read file bytes once; Streamlit UploadedFile is a file-like object.
        file_bytes = file.read()
        files = {"file": (file.name, file_bytes, "application/pdf")}

        response = requests.post(url, files=files, timeout=_UPLOAD_TIMEOUT)
        response.raise_for_status()

        payload = response.json()
        return {
            "success": True,
            "message": payload.get("message", "Upload successful."),
            "filename": payload.get("filename"),
            "total_chunks": payload.get("total_chunks"),
            "indexed_chunks": payload.get("indexed_chunks"),
        }

    except requests.exceptions.ConnectionError:
        return _failure(f"Backend unreachable at {BACKEND_URL}.")
    except requests.exceptions.Timeout:
        return _failure(f"Request timed out after {_UPLOAD_TIMEOUT}s.")
    except requests.exceptions.HTTPError as exc:
        status = exc.response.status_code
        try:
            detail = exc.response.json().get("detail", "Unknown error.")
        except Exception:
            detail = exc.response.text or "Unknown error."
        return _failure(f"Backend error {status}: {detail}")
    except Exception as exc:  # noqa: BLE001
        return _failure(f"Unexpected error: {exc}")


def ask_question(question: str) -> dict:
    """
    Send a question to the FastAPI /ask endpoint and return a structured result.

    Args:
        question: The user's natural language question string.

    Returns:
        dict with keys:
            - success (bool): True if the backend returned an answer.
            - answer (str | None): The LLM-generated answer.
            - retrieved_chunks (int): Number of context chunks used.
            - sources (list[dict]): Each item has source_file_name and chunk_index.
            - message (str): Human-readable status / error description.
    """
    url = f"{BACKEND_URL}/ask"

    _failure = lambda msg: {  # noqa: E731
        "success": False,
        "answer": None,
        "retrieved_chunks": 0,
        "sources": [],
        "message": msg,
    }

    if not question or not question.strip():
        return _failure("Question must not be empty.")

    try:
        response = requests.post(
            url,
            json={"question": question.strip()},
            timeout=_UPLOAD_TIMEOUT,  # LLM calls can take time
        )
        response.raise_for_status()

        payload = response.json()
        return {
            "success": True,
            "answer": payload.get("answer", ""),
            "retrieved_chunks": payload.get("retrieved_chunks", 0),
            "sources": payload.get("sources", []),
            "message": "OK",
        }

    except requests.exceptions.ConnectionError:
        return _failure(f"Backend unreachable at {BACKEND_URL}.")
    except requests.exceptions.Timeout:
        return _failure(f"Request timed out after {_UPLOAD_TIMEOUT}s.")
    except requests.exceptions.HTTPError as exc:
        status = exc.response.status_code
        try:
            detail = exc.response.json().get("detail", "Unknown error.")
        except Exception:
            detail = exc.response.text or "Unknown error."
        return _failure(f"Backend error {status}: {detail}")
    except Exception as exc:  # noqa: BLE001
        return _failure(f"Unexpected error: {exc}")