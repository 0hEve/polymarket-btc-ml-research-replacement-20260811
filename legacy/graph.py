import socket
import json
import threading
import time
import matplotlib.pyplot as plt
import matplotlib.animation as animation

# --- Data Structures ---
t = []
y = []
n = []
current_slug = "Waiting for connection..."


# --- Socket Listener Thread ---
def socket_listener():
    global current_slug, t, y, n

    while True:
        try:
            print("🚀 Graph launching... waiting for data from Logger.")
            with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                s.connect(("localhost", 65432))
                print("✅ Connected to Logger on port 65432")

                # Create a file-like object to read line by line
                sock_file = s.makefile('r', encoding='utf-8')
                for line in sock_file:
                    if not line.strip():
                        continue

                    try:
                        data = json.loads(line)

                        # 1. NEW LOGIC: Only process price ticks, safely ignore L2 order book messages
                        if data.get("type") == "tick":
                            new_slug = data.get("slug", "Unknown")

                            # Clear the graph automatically when the market changes (e.g., next 5m slot)
                            if new_slug != current_slug:
                                current_slug = new_slug
                                t.clear()
                                y.clear()
                                n.clear()

                            t.append(data.get("t", 0))
                            y.append(data.get("y", 0.0))
                            n.append(data.get("n", 0.0))

                            # Memory safeguard: keep only the latest 2000 ticks so the graph doesn't lag over time
                            if len(t) > 2000:
                                t.pop(0)
                                y.pop(0)
                                n.pop(0)

                    except json.JSONDecodeError:
                        pass

        except ConnectionRefusedError:
            print("⚠️ Connection failed. Retrying in 2s...")
            time.sleep(2)
        except Exception as e:
            print(f"⚠️ Socket connection dropped: {e}. Retrying in 2s...")
            time.sleep(2)


# Start the background thread for continuous listening
listener_thread = threading.Thread(target=socket_listener, daemon=True)
listener_thread.start()

# --- Matplotlib Setup ---
plt.style.use('dark_background')
fig, ax = plt.subplots(figsize=(10, 6))


def init():
    ax.clear()
    return []


def update(frame):
    ax.clear()

    # 2. NEW LOGIC: Prevent IndexError by checking if lists are empty before calling [-1]
    if len(y) == 0 or len(n) == 0:
        ax.set_title(f"Market: {current_slug} | Waiting for price ticks...", fontsize=12, color='white')
    else:
        # Your original UI formatting
        ax.set_title(f"Market: {current_slug} | Latest: YES {y[-1]:.2f} / NO {n[-1]:.2f}", fontsize=12, color='white')

        # Plot YES (green) and NO (red)
        ax.plot(t, y, label="YES", color='#00ff00', linewidth=2)
        ax.plot(t, n, label="NO", color='#ff0000', linewidth=2)

    ax.set_xlabel("Time (ms)", color='white')
    ax.set_ylabel("Price", color='white')
    ax.set_ylim(0, 1.0)
    ax.legend(loc='upper right')
    ax.grid(True, linestyle='--', alpha=0.3)

    return []


# 3. NEW LOGIC: cache_frame_data=False suppresses the UserWarning in your console
ani = animation.FuncAnimation(
    fig,
    update,
    init_func=init,
    interval=100,
    blit=False,
    cache_frame_data=False
)

# Adjust layout and launch UI
plt.tight_layout()
plt.show()