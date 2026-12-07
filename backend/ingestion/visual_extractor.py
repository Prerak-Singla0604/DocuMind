import fitz  # PyMuPDF
from backend.core.storage import get_blob_store
from backend.generation.provider_factory import get_generator
from typing import List, Dict, Any
import structlog

logger = structlog.get_logger()

def extract_images_from_pdf(file_path: str, min_size_kb: int = 5) -> List[Dict[str, Any]]:
    """
    Extracts images from a PDF, filters out tiny icons,
    and returns image bytes + page number.
    """
    doc = fitz.open(file_path)
    images = []
    
    for page_num, page in enumerate(doc):
        image_list = page.get_images(full=True)
        for img_index, img_info in enumerate(image_list):
            xref = img_info[0]
            base_image = doc.extract_image(xref)
            image_bytes = base_image["image"]
            
            # Skip tiny images (icons, bullets, etc.)
            if len(image_bytes) < min_size_kb * 1024:
                continue
            
            images.append({
                "image_bytes": image_bytes,
                "page_number": page_num + 1,
                "ext": base_image["ext"],
                "index": img_index
            })
    
    doc.close()
    return images

def describe_image_with_gemini(image_bytes: bytes, ext: str, page_num: int) -> str:
    """
    Sends an image to Gemini Vision and gets a text description.
    Uses the free-tier multimodal endpoint.
    """
    # No fixed sleep: free-tier 429s are absorbed by the generator's backoff.
    mime_type = "image/jpeg" if ext.lower() in ("jpg", "jpeg") else f"image/{ext.lower()}"

    prompt = """Describe this image/diagram/chart in detail for a search index.
Include:
- What type of visual this is (chart, diagram, photo, table, flowchart, etc.)
- All text/labels visible in the image
- Key data points, relationships, or information conveyed
- The overall meaning or purpose of this visual

Be thorough and factual. This description will be used for search retrieval."""
    
    try:
        return get_generator().complete(prompt, image=(image_bytes, mime_type))
    except Exception as e:
        logger.warning("Gemini vision failed", page=page_num, error=str(e))
        return ""

def extract_visual_chunks(file_path: str, filename: str) -> List[Dict[str, Any]]:
    """
    Full pipeline: extract images → describe via Gemini → return as chunks.
    Returns list of {"text": description, "metadata": {...}}
    """
    images = extract_images_from_pdf(file_path)
    visual_chunks = []
    
    for img in images:
        description = describe_image_with_gemini(
            img["image_bytes"], img["ext"], img["page_number"]
        )
        
        if not description.strip():
            continue
        
        # Keep the image in shared storage (local dir or S3) for later display.
        image_key = f"images/{filename}/p{img['page_number']}_i{img['index']}.{img['ext']}"
        get_blob_store().put(image_key, img["image_bytes"])
        
        visual_chunks.append({
            "text": f"[FIGURE from {filename}, Page {img['page_number']}]\n{description}",
            "metadata": {
                "source": filename,
                "page_number": img["page_number"],
                "chunk_type": "visual",
                "image_key": image_key
            }
        })
    
    logger.info("Visual extraction complete",
                filename=filename,
                images_found=len(images),
                chunks_created=len(visual_chunks))
    
    return visual_chunks
