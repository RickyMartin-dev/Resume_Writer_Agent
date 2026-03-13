#!/usr/bin/env python3
"""
Chat History Manager
View and analyze chat history from resume tailoring sessions
"""

import json
from pathlib import Path
from datetime import datetime


class ChatHistoryManager:
    """Manage and view chat histories from agent runs"""

    def __init__(self, history_dir: str = "chat_histories"):
        self.history_dir = Path(history_dir)
        self.history_dir.mkdir(exist_ok=True)

    def save_history(self, state: dict, job_title: str, model_name: str):
        """Save chat history from a state"""
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        safe_title = "".join(c for c in job_title if c.isalnum() or c in (' ', '-', '_')).strip()
        safe_title = safe_title.replace(' ', '_')[:50]
        model_short = model_name.split('-')[0]

        filename = f"{timestamp}_{safe_title}_{model_short}_history.json"
        filepath = self.history_dir / filename

        history_data = {
            "timestamp": timestamp,
            "job_title": job_title,
            "model_name": model_name,
            "iterations": state.get("iteration", 0),
            "final_score": state.get("grade_score", 0),
            "score_history": state.get("score_history", []),
            "messages": [
                {
                    "type": msg.__class__.__name__,
                    "content": msg.content
                }
                for msg in state.get("messages", [])
            ]
        }

        with open(filepath, 'w', encoding='utf-8') as f:
            json.dump(history_data, f, indent=2)

        return filepath

    def list_histories(self):
        """List all saved chat histories"""
        histories = sorted(self.history_dir.glob("*.json"), reverse=True)
        return histories

    def load_history(self, filepath: Path):
        """Load a chat history file"""
        with open(filepath, 'r', encoding='utf-8') as f:
            return json.load(f)

    def display_history(self, filepath: Path):
        """Display a chat history in readable format"""
        history = self.load_history(filepath)

        print("\n" + "=" * 80)
        print("💬 CHAT HISTORY")
        print("=" * 80)
        print(f"\nJob: {history['job_title']}")
        print(f"Model: {history['model_name']}")
        print(f"Date: {history['timestamp']}")
        print(f"Iterations: {history['iterations']}")
        print(f"Final Score: {history['final_score']}/100")
        score_history = history.get("score_history", [])
        if score_history:
            print(f"Score History: {' → '.join(str(s) for s in score_history)}")
        print("\n" + "-" * 80)
        print("CONVERSATION")
        print("-" * 80 + "\n")

        for i, msg in enumerate(history['messages'], 1):
            role = "🧑 User" if msg['type'] == "HumanMessage" else "🤖 Assistant"
            print(f"{role} (Message {i}):")
            print(f"  {msg['content']}")
            print()

    def compare_histories(self, filepaths: list):
        """Compare multiple chat histories"""
        print("\n" + "=" * 80)
        print("📊 HISTORY COMPARISON")
        print("=" * 80 + "\n")

        histories = [self.load_history(fp) for fp in filepaths]

        print(f"{'Model':<20} {'Job':<30} {'Score':>8} {'Iterations':>12} {'Score History'}")
        print("-" * 100)

        for history in histories:
            job_short = history['job_title'][:28]
            score_hist = history.get("score_history", [])
            hist_str = ' → '.join(str(s) for s in score_hist) if score_hist else "N/A"
            print(f"{history['model_name']:<20} {job_short:<30} "
                  f"{history['final_score']:>8}/100 {history['iterations']:>12}  {hist_str}")


def main():
    """Interactive chat history viewer"""
    manager = ChatHistoryManager()

    while True:
        print("\n" + "=" * 80)
        print("💬 CHAT HISTORY MANAGER")
        print("=" * 80)
        print("\n1. List all histories")
        print("2. View a specific history")
        print("3. Compare histories")
        print("4. Quit")

        choice = input("\nChoice (1-4): ").strip()

        if choice == "4":
            print("\n👋 Goodbye!")
            break

        elif choice == "1":
            histories = manager.list_histories()

            if not histories:
                print("\n📭 No chat histories found")
                continue

            print(f"\n📚 Found {len(histories)} chat histories:\n")
            for i, hist in enumerate(histories[:20], 1):
                print(f"{i}. {hist.name}")

            if len(histories) > 20:
                print(f"\n... and {len(histories) - 20} more")

        elif choice == "2":
            histories = manager.list_histories()

            if not histories:
                print("\n📭 No chat histories found")
                continue

            print(f"\n📚 Select a history (1-{len(histories)}):\n")
            for i, hist in enumerate(histories[:10], 1):
                print(f"{i}. {hist.name}")

            try:
                idx = int(input("\nEnter number: ").strip()) - 1
                if 0 <= idx < len(histories):
                    manager.display_history(histories[idx])
                else:
                    print("❌ Invalid selection")
            except ValueError:
                print("❌ Invalid input")

        elif choice == "3":
            histories = manager.list_histories()

            if len(histories) < 2:
                print("\n❌ Need at least 2 histories to compare")
                continue

            print(f"\n📚 Select histories to compare (comma-separated numbers):\n")
            for i, hist in enumerate(histories[:10], 1):
                print(f"{i}. {hist.name}")

            try:
                indices = [int(x.strip()) - 1 for x in input("\nEnter numbers: ").split(',')]
                selected = [histories[i] for i in indices if 0 <= i < len(histories)]

                if len(selected) >= 2:
                    manager.compare_histories(selected)
                else:
                    print("❌ Need at least 2 histories")
            except (ValueError, IndexError):
                print("❌ Invalid input")

        else:
            print("❌ Invalid choice")


if __name__ == "__main__":
    main()






# #!/usr/bin/env python3
# """
# Chat History Manager
# View and analyze chat history from resume tailoring sessions
# """

# import json
# from pathlib import Path
# from datetime import datetime


# class ChatHistoryManager:
#     """Manage and view chat histories from agent runs"""
    
#     def __init__(self, history_dir: str = "chat_histories"):
#         self.history_dir = Path(history_dir)
#         self.history_dir.mkdir(exist_ok=True)
    
#     def save_history(self, state: dict, job_title: str, model_name: str):
#         """Save chat history from a state"""
#         timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
#         safe_title = "".join(c for c in job_title if c.isalnum() or c in (' ', '-', '_')).strip()
#         safe_title = safe_title.replace(' ', '_')[:50]
#         model_short = model_name.split('-')[0]
        
#         filename = f"{timestamp}_{safe_title}_{model_short}_history.json"
#         filepath = self.history_dir / filename
        
#         history_data = {
#             "timestamp": timestamp,
#             "job_title": job_title,
#             "model_name": model_name,
#             "iterations": state.get("iteration", 0),
#             "final_score": state.get("grade_score", 0),
#             "messages": [
#                 {
#                     "type": msg.__class__.__name__,
#                     "content": msg.content
#                 }
#                 for msg in state.get("messages", [])
#             ]
#         }
        
#         with open(filepath, 'w', encoding='utf-8') as f:
#             json.dump(history_data, f, indent=2)
        
#         return filepath
    
#     def list_histories(self):
#         """List all saved chat histories"""
#         histories = sorted(self.history_dir.glob("*.json"), reverse=True)
#         return histories
    
#     def load_history(self, filepath: Path):
#         """Load a chat history file"""
#         with open(filepath, 'r', encoding='utf-8') as f:
#             return json.load(f)
    
#     def display_history(self, filepath: Path):
#         """Display a chat history in readable format"""
#         history = self.load_history(filepath)
        
#         print("\n" + "="*80)
#         print("💬 CHAT HISTORY")
#         print("="*80)
#         print(f"\nJob: {history['job_title']}")
#         print(f"Model: {history['model_name']}")
#         print(f"Date: {history['timestamp']}")
#         print(f"Iterations: {history['iterations']}")
#         print(f"Final Score: {history['final_score']}/100")
#         print("\n" + "-"*80)
#         print("CONVERSATION")
#         print("-"*80 + "\n")
        
#         for i, msg in enumerate(history['messages'], 1):
#             role = "🧑 User" if msg['type'] == "HumanMessage" else "🤖 Assistant"
#             print(f"{role} (Message {i}):")
#             print(f"  {msg['content']}")
#             print()
    
#     def compare_histories(self, filepaths: list):
#         """Compare multiple chat histories"""
#         print("\n" + "="*80)
#         print("📊 HISTORY COMPARISON")
#         print("="*80 + "\n")
        
#         histories = [self.load_history(fp) for fp in filepaths]
        
#         print(f"{'Model':<20} {'Job':<30} {'Score':>8} {'Iterations':>12}")
#         print("-"*80)
        
#         for history in histories:
#             job_short = history['job_title'][:28]
#             print(f"{history['model_name']:<20} {job_short:<30} "
#                   f"{history['final_score']:>8}/100 {history['iterations']:>12}")


# def main():
#     """Interactive chat history viewer"""
#     manager = ChatHistoryManager()
    
#     while True:
#         print("\n" + "="*80)
#         print("💬 CHAT HISTORY MANAGER")
#         print("="*80)
#         print("\n1. List all histories")
#         print("2. View a specific history")
#         print("3. Compare histories")
#         print("4. Quit")
        
#         choice = input("\nChoice (1-4): ").strip()
        
#         if choice == "4":
#             print("\n👋 Goodbye!")
#             break
        
#         elif choice == "1":
#             histories = manager.list_histories()
            
#             if not histories:
#                 print("\n📭 No chat histories found")
#                 continue
            
#             print(f"\n📚 Found {len(histories)} chat histories:\n")
#             for i, hist in enumerate(histories[:20], 1):  # Show last 20
#                 print(f"{i}. {hist.name}")
            
#             if len(histories) > 20:
#                 print(f"\n... and {len(histories) - 20} more")
        
#         elif choice == "2":
#             histories = manager.list_histories()
            
#             if not histories:
#                 print("\n📭 No chat histories found")
#                 continue
            
#             print(f"\n📚 Select a history (1-{len(histories)}):\n")
#             for i, hist in enumerate(histories[:10], 1):
#                 print(f"{i}. {hist.name}")
            
#             try:
#                 idx = int(input("\nEnter number: ").strip()) - 1
#                 if 0 <= idx < len(histories):
#                     manager.display_history(histories[idx])
#                 else:
#                     print("❌ Invalid selection")
#             except ValueError:
#                 print("❌ Invalid input")
        
#         elif choice == "3":
#             histories = manager.list_histories()
            
#             if len(histories) < 2:
#                 print("\n❌ Need at least 2 histories to compare")
#                 continue
            
#             print(f"\n📚 Select histories to compare (comma-separated numbers):\n")
#             for i, hist in enumerate(histories[:10], 1):
#                 print(f"{i}. {hist.name}")
            
#             try:
#                 indices = [int(x.strip()) - 1 for x in input("\nEnter numbers: ").split(',')]
#                 selected = [histories[i] for i in indices if 0 <= i < len(histories)]
                
#                 if len(selected) >= 2:
#                     manager.compare_histories(selected)
#                 else:
#                     print("❌ Need at least 2 histories")
#             except (ValueError, IndexError):
#                 print("❌ Invalid input")
        
#         else:
#             print("❌ Invalid choice")


# if __name__ == "__main__":
#     main()