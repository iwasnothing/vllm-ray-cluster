import time
import requests
import json

# --- CONFIGURATION ---
API_URL = "http://localhost:8000/v1/chat/completions"
# EXACT model path used in your docker command
MODEL_NAME = "/models/Qwen/Qwen3-235B-A22B-Instruct-GPTQ-Int4" 
MAX_TOKENS = 512  # Generate enough tokens to get a stable speed reading

def run_benchmark():
    print(f"🚀 Starting Benchmark for: {MODEL_NAME}")
    print(f"Connecting to: {API_URL} ...\n")

    payload = {
        "model": MODEL_NAME,
        "messages": [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "Write a long, detailed essay about the history of the internet, covering ARPANET to modern fiber optics."}
        ],
        "max_tokens": MAX_TOKENS,
        "temperature": 0.7,
        "stream": True  # Streaming is required to measure TTFT vs Generation Speed
    }

    try:
        start_time = time.time()
        response = requests.post(API_URL, json=payload, stream=True)
        response.raise_for_status()

        first_token_time = None
        token_count = 0
        
        print("Generating...", end="", flush=True)

        for line in response.iter_lines():
            if line:
                line = line.decode('utf-8')
                if line.startswith("data: "):
                    data_str = line[6:]
                    if data_str == "[DONE]":
                        break
                    
                    try:
                        data = json.loads(data_str)
                        content = data['choices'][0]['delta'].get('content', '')
                        
                        if content:
                            if first_token_time is None:
                                first_token_time = time.time()
                            token_count += 1
                            # Print a dot every 20 tokens to show progress
                            if token_count % 20 == 0:
                                print(".", end="", flush=True)
                                
                    except json.JSONDecodeError:
                        continue

        end_time = time.time()
        print("\n\n✅ Generation Complete!\n")

        # --- CALCULATIONS ---
        total_time = end_time - start_time
        ttft = first_token_time - start_time if first_token_time else 0
        generation_time = end_time - first_token_time if first_token_time else 0
        
        # Avoid division by zero
        gen_speed = (token_count - 1) / generation_time if generation_time > 0 else 0
        total_speed = token_count / total_time if total_time > 0 else 0

        # --- REPORT ---
        print("="*40)
        print(f"📊 BENCHMARK RESULTS")
        print("="*40)
        print(f"Total Tokens Generated : {token_count}")
        print(f"Time to First Token    : {ttft:.4f} s  (Latency)")
        print(f"Generation Speed       : {gen_speed:.2f} tok/s (Throughput)")
        print(f"Total Duration         : {total_time:.2f} s")
        print("="*40)

        if gen_speed < 5.0:
            print("\n⚠️  NOTE: Speed seems low. Ensure 'tensor-parallel-size=2' is active.")
        elif gen_speed > 20.0:
            print("\n🚀 NOTE: Excellent performance for a 235B model!")

    except Exception as e:
        print(f"\n❌ Error during benchmark: {e}")

if __name__ == "__main__":
    run_benchmark()
