from crewai import Agent, Crew, Process, Task
from crewai_tools import SerperDevTool


def kickoff_content_crew(inputs: dict):
    topic = inputs.get("topic", "AI Agents")

    search_tool = SerperDevTool()

    researcher = Agent(
    role=f"{topic} Senior Data Researcher",
    goal=f"Uncover cutting-edge developments in {topic}",
    backstory=(
        "You're a seasoned researcher who finds relevant information "
        "and presents it clearly."
    ),
    llm="ollama/llama3.2:3b",
    tools=[search_tool],
    verbose=True,
)

    research_task = Task(
        description=(
            f"Conduct thorough research about {topic}. "
            "Use web search to find recent, credible information."
        ),
        expected_output=(
    "Write a detailed markdown research report of approximately 800-1200 words. "
    "The report MUST be at least 800 words. "
    "Use the following sections:\n"
    "# Executive Summary\n"
    "## Key Trends\n"
    "## Notable Tools and Companies\n"
    "## Recent Developments\n"
    "## Implications\n"
    "## Conclusion\n"
    "Use information gathered from web search. "
    "Explain each section in several detailed paragraphs. "
    "Do not give a short answer or a brief summary. "
    "Do not use a fenced code block around the report."
),
        agent=researcher,
        output_file="output/report.md",
    )

    crew = Crew(
        agents=[researcher],
        tasks=[research_task],
        process=Process.sequential,
        verbose=True,
    )

    return crew.kickoff()