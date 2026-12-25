"""تست Model Router"""

from models.model_router import get_router, MODEL_PROFILES

router = get_router()

print("=== Model Router Status ===")
status = router.status()
print(f"Active model: {status['active']}")
print(f"Available models: {status['available']}")
print("\nProfiles:")
for name, info in status["profiles"].items():
    print(f"  {name}: {info['vram_mb']}MB, {info['speed']}, {info['use_for']}")

print("\n=== Best model for tasks ===")
for task in ["voice", "daily", "heavy"]:
    best = router.get_best_for(task)
    print(f"  {task} -> {best}")

print("\n=== Quick test with active model ===")
client = router.get_client()
reply = client.generate("سلام. یک جمله کوتاه بگو.", system="تو ROOM_AI هستی.")
print(f"Reply: {reply}")