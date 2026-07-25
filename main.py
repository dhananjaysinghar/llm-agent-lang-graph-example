from agent import create_agent


def main():
    agent = create_agent()

    print("LangGraph Single Agent - Chat Interface")
    print("Type 'quit' to exit.\n")

    messages = []
    while True:
        user_input = input("You: ")
        if user_input.lower() in ("quit", "exit", "q"):
            break

        messages.append(("user", user_input))
        result = agent.invoke({"messages": messages})
        messages = result["messages"]

        print(f"AI: {messages[-1].content}\n")


if __name__ == "__main__":
    main()