from fastapi import FastAPI, UploadFile, File, Form
from contextlib import asynccontextmanager
import wandb
from model_invoker import get_invoker
import uvicorn

# Initialize W&B
wandb.init(project="medgemma-healthmate", job_type="production-server")

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Load model on startup
    print("Initializing MedGemma Model...")
    get_invoker() 
    print("Model Initialized.")
    yield
    # Cleanup
    print("Shutting down...")

app = FastAPI(lifespan=lifespan)

@app.post("/chat")
async def chat_endpoint(
    prompt: str = Form(...),
    image: UploadFile = File(None)
):
    invoker = get_invoker()
    
    image_bytes = None
    if image:
        image_bytes = await image.read()
    
    # Log input to W&B
    wandb.log({"user_prompt": prompt, "has_image": image is not None})

    response_text = invoker.process_query(prompt, image_bytes)
    
    # Log output
    wandb.log({"model_response": response_text})
    
    return {"response": response_text}

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8000)
