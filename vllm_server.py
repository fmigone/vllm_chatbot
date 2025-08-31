#!/usr/bin/env python3
"""
vLLM-powered GPT chatbot server with FastAPI
Supports streaming responses and chat completions API
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from typing import List, Optional, Dict, Any, AsyncGenerator
import json
import uuid
from vllm import LLM, SamplingParams
from vllm.engine.arg_utils import AsyncEngineArgs
from vllm.engine.async_llm_engine import AsyncLLMEngine
import asyncio
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# FastAPI app
app = FastAPI(title="vLLM GPT Chatbot API", version="1.0.0")

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Pydantic models
class ChatMessage(BaseModel):
    role: str  # "system", "user", "assistant"
    content: str

class ChatRequest(BaseModel):
    messages: List[ChatMessage]
    model: Optional[str] = "microsoft/DialoGPT-medium"
    temperature: Optional[float] = 0.7
    max_tokens: Optional[int] = 512
    stream: Optional[bool] = False
    top_p: Optional[float] = 0.9
    frequency_penalty: Optional[float] = 0.0
    presence_penalty: Optional[float] = 0.0

class ChatResponse(BaseModel):
    id: str
    object: str = "chat.completion"
    model: str
    choices: List[Dict[str, Any]]
    usage: Dict[str, int]

# Global engine variable
engine: Optional[AsyncLLMEngine] = None

async def create_engine(model_name: str = "microsoft/DialoGPT-medium"):
    """Create and initialize the vLLM engine"""
    global engine
    
    try:
        # Configure engine arguments
        engine_args = AsyncEngineArgs(
            model=model_name,
            tokenizer=model_name,
            tensor_parallel_size=1,  # Adjust based on your GPU setup
            dtype="float16",  # Use float16 for better performance
            max_model_len=2048,  # Adjust based on model and memory
            gpu_memory_utilization=0.8,
            enforce_eager=False,
            disable_log_stats=False,
        )
        
        engine = AsyncLLMEngine.from_engine_args(engine_args)
        logger.info(f"Successfully initialized vLLM engine with model: {model_name}")
        return engine
    except Exception as e:
        logger.error(f"Failed to initialize vLLM engine: {e}")
        raise

def format_chat_prompt(messages: List[ChatMessage]) -> str:
    """Format chat messages into a single prompt"""
    prompt = ""
    for message in messages:
        if message.role == "system":
            prompt += f"System: {message.content}\n"
        elif message.role == "user":
            prompt += f"Human: {message.content}\n"
        elif message.role == "assistant":
            prompt += f"Assistant: {message.content}\n"
    
    prompt += "Assistant: "
    return prompt

async def generate_stream_response(
    prompt: str, 
    sampling_params: SamplingParams,
    request_id: str
) -> AsyncGenerator[str, None]:
    """Generate streaming response"""
    try:
        async for request_output in engine.generate(prompt, sampling_params, request_id):
            if request_output.outputs:
                output = request_output.outputs[0]
                if output.text:
                    chunk = {
                        "id": request_id,
                        "object": "chat.completion.chunk",
                        "model": "gpt-oss",
                        "choices": [{
                            "index": 0,
                            "delta": {"content": output.text},
                            "finish_reason": None
                        }]
                    }
                    yield f"data: {json.dumps(chunk)}\n\n"
        
        # Send final chunk
        final_chunk = {
            "id": request_id,
            "object": "chat.completion.chunk",
            "model": "gpt-oss",
            "choices": [{
                "index": 0,
                "delta": {},
                "finish_reason": "stop"
            }]
        }
        yield f"data: {json.dumps(final_chunk)}\n\n"
        yield "data: [DONE]\n\n"
        
    except Exception as e:
        logger.error(f"Error in stream generation: {e}")
        error_chunk = {
            "error": {"message": str(e), "type": "generation_error"}
        }
        yield f"data: {json.dumps(error_chunk)}\n\n"

@app.on_event("startup")
async def startup_event():
    """Initialize the vLLM engine on startup"""
    await create_engine()

@app.get("/")
async def root():
    return {"message": "vLLM GPT Chatbot API is running!"}

@app.get("/health")
async def health_check():
    return {"status": "healthy", "engine_ready": engine is not None}

@app.post("/v1/chat/completions")
async def chat_completions(request: ChatRequest):
    """OpenAI-compatible chat completions endpoint"""
    if not engine:
        raise HTTPException(status_code=500, detail="Engine not initialized")
    
    try:
        # Format the prompt from chat messages
        prompt = format_chat_prompt(request.messages)
        
        # Create sampling parameters
        sampling_params = SamplingParams(
            temperature=request.temperature,
            top_p=request.top_p,
            max_tokens=request.max_tokens,
            frequency_penalty=request.frequency_penalty,
            presence_penalty=request.presence_penalty,
        )
        
        request_id = str(uuid.uuid4())
        
        # Handle streaming response
        if request.stream:
            return StreamingResponse(
                generate_stream_response(prompt, sampling_params, request_id),
                media_type="text/plain",
                headers={"Cache-Control": "no-cache"}
            )
        
        # Handle non-streaming response
        outputs = []
        async for request_output in engine.generate(prompt, sampling_params, request_id):
            outputs.append(request_output)
        
        if not outputs or not outputs[-1].outputs:
            raise HTTPException(status_code=500, detail="No output generated")
        
        final_output = outputs[-1].outputs[0]
        
        response = ChatResponse(
            id=request_id,
            model=request.model or "gpt-oss",
            choices=[{
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": final_output.text
                },
                "finish_reason": "stop"
            }],
            usage={
                "prompt_tokens": len(prompt.split()),  # Rough estimate
                "completion_tokens": len(final_output.text.split()),
                "total_tokens": len(prompt.split()) + len(final_output.text.split())
            }
        )
        
        return response
        
    except Exception as e:
        logger.error(f"Error in chat completion: {e}")
        raise HTTPException(status_code=500, detail=str(e))

@app.get("/v1/models")
async def list_models():
    """List available models"""
    return {
        "object": "list",
        "data": [
            {
                "id": "gpt-oss",
                "object": "model",
                "created": 1677610602,
                "owned_by": "vllm"
            }
        ]
    }

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)