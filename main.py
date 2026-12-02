import argparse
import sys
from pathlib import Path
from uuid import uuid4

from dotenv import load_dotenv
from langgraph.types import Command

from mas.graph import build_graph, create_checkpointer

load_dotenv()

DATABASE = Path(__file__).parent / "sessions.sqlite"


def print_new_messages(values: dict, already_printed: int) -> int:
    messages = values.get("messages", [])
    for number, message in enumerate(messages[already_printed:], start=already_printed + 1):
        print(f"\n[{number}] {message}")
    return len(messages)


def run(graph, session_id: str, task: str | None) -> None:
    config = {"configurable": {"thread_id": session_id}}
    printed = 0
    resumed = task is None

    if resumed:
        snapshot = graph.get_state(config)
        if not snapshot.values:
            sys.exit(f"Nie ma sesji o ID {session_id}.")
        printed = len(snapshot.values["messages"])
        print(f"Wznowiono sesję {session_id}.\nZadanie: {snapshot.values['task']}")
        if not snapshot.next:
            print(snapshot.values["output_to_student"])
            print("Ta sesja jest już zakończona.")
            return
        if not snapshot.interrupts:  # przerwana w trakcie pracy węzła
            graph.invoke(None, config)
    else:
        graph.invoke({"session_id": session_id, "task": task}, config)

    while True:
        snapshot = graph.get_state(config)
        printed = print_new_messages(snapshot.values, printed)
        print(f"\n>>> {snapshot.values['output_to_student']}")
        if not snapshot.interrupts:
            return

        try:
            text = input(f"{snapshot.interrupts[0].value['prompt']} ('q' = przerwij)\n> ")
        except (EOFError, KeyboardInterrupt):
            text = "q"
        if text.strip().lower() == "q":
            print(f"\nSesja zapisana. Wznowienie: python main.py --session {session_id}")
            return

        graph.invoke(Command(resume={"text": text, "resumed": resumed}), config)
        resumed = False


def main() -> None:
    parser = argparse.ArgumentParser(description="System wieloagentowy AASD")
    parser.add_argument("task", nargs="*", help="treść zadania (nowa sesja)")
    parser.add_argument("--session", help="ID sesji do wznowienia")
    args = parser.parse_args()

    graph = build_graph(create_checkpointer(str(DATABASE)))

    if args.session:
        run(graph, args.session, task=None)
        return

    task = (" ".join(args.task) or input("Podaj treść zadania: ")).strip()
    if not task:
        sys.exit("Treść zadania nie może być pusta.")
    run(graph, f"session-{uuid4().hex[:8]}", task)


if __name__ == "__main__":
    main()
