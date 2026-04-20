import asyncio
import threading
import multiprocessing
import time
import re
from typing import Union

def cpu_intensive_task(expression: str):
    """
    Parses a math expression string (e.g., "100 + 200") and calculates the result.
    Supported: +, -, *, /, **, %
    """
    try:
        # Regex to find: [number] [operator] [number]
        match = re.search(r"(\d+)\s*(\*\*|[\+\-\*/%])\s*(\d+)", expression)
        if not match:
            return {"expression": expression, "result": "Error: Invalid Format", "status": "Failed"}
        
        a = int(match.group(1))
        op = match.group(2)
        b = int(match.group(3))
        
        if op == "+": result = a + b
        elif op == "-": result = a - b
        elif op == "*": result = a * b
        elif op == "/": result = a / b if b != 0 else "Error: Div by 0"
        elif op == "**": result = a ** b
        elif op == "%": result = a % b if b != 0 else "Error: Div by 0"
        else: result = "Unsupported Op"
            
        return {
            "input": expression,
            "result": result,
            "status": "Success"
        }
    except Exception as e:
        return {"input": expression, "error": str(e), "status": "Failed"}

async def async_io_task(seconds: int):
    await asyncio.sleep(seconds)
    return f"Waited {seconds} seconds"

def background_thread_worker(task_name: str):
    print(f"Thread {task_name} started.")
    time.sleep(2)
    print(f"Thread {task_name} finished.")

class DataProcessor:
    def run_parallel_processing(self, expressions: list):
        with multiprocessing.Pool(processes=multiprocessing.cpu_count()) as pool:
            results = pool.map(cpu_intensive_task, expressions)
        return results

    def start_background_maintenance(self):
        t = threading.Thread(target=background_thread_worker, args=("Cleanup",))
        t.start()
