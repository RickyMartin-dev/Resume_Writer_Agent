#!/usr/bin/env python3
"""
LangGraph Resume Tailoring Agent with Grading
Multi-model support (Anthropic, OpenAI, Gemini) with chat history
"""

import os
import re
import json
from datetime import datetime
from pathlib import Path
from typing import TypedDict, Annotated, Literal
from operator import add

from langgraph.graph import StateGraph, END
from langchain_anthropic import ChatAnthropic
from langchain_openai import ChatOpenAI
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage

from dotenv import load_dotenv

# Load variables from .env file
load_dotenv()


# State definition
class AgentState(TypedDict):
    """State for the resume tailoring agent"""
    # Input
    original_resume: str
    job_posting: str
    job_title: str
    model_name: str

    # Processing
    tailored_resume: str
    grade_score: int
    grade_feedback: str

    # Chat history
    messages: Annotated[list, add]

    # Control flow
    iteration: int
    max_iterations: int
    should_revise: bool
    
    # Tracking improvement across iterations
    score_history: Annotated[list, add]


class ResumeAgent:
    """LangGraph-based resume tailoring agent with multi-model support"""

    def __init__(self):
        self.supported_models = {
            "anthropic": {
                "claude-sonnet-4": "claude-sonnet-4-20250514",
                "claude-opus-4": "claude-opus-4-20250514",
                "claude-haiku-4": "claude-haiku-4-20250514"
            },
            "openai": {
                "gpt-5.2": "gpt-5.2",
                "gpt-5-mini-2025-08-07": "gpt-5-mini-2025-08-07",
                "gpt-4o": "gpt-4o",
                "gpt-4o-mini": "gpt-4o-mini",
                "gpt-4-turbo": "gpt-4-turbo"
            },
            "gemini": {
                "gemini-2.5-flash": "gemini-2.5-flash",
                "gemini-3-flash-preview": "gemini-3-flash-preview",
                "gemini-2.0-flash": "gemini-2.0-flash-exp",
                "gemini-1.5-pro": "gemini-1.5-pro",
                "gemini-1.5-flash": "gemini-1.5-flash"
            }
        }

        # Build the graph
        self.graph = self._build_graph()

    def _get_llm(self, model_name: str, temperature: float = 0):
        """Get the appropriate LLM based on model name"""
        if model_name.startswith("claude"):
            api_key = os.environ.get("ANTHROPIC_API_KEY")
            if not api_key:
                raise ValueError("ANTHROPIC_API_KEY not set")
            model_id = self.supported_models["anthropic"].get(model_name)
            return ChatAnthropic(model=model_id, api_key=api_key, temperature=temperature)

        elif model_name.startswith("gpt"):
            api_key = os.environ.get("OPENAI_API_KEY")
            if not api_key:
                raise ValueError("OPENAI_API_KEY not set")
            model_id = self.supported_models["openai"].get(model_name)
            return ChatOpenAI(model=model_id, api_key=api_key, temperature=temperature)

        elif model_name.startswith("gemini"):
            api_key = os.environ.get("GOOGLE_API_KEY")
            if not api_key:
                raise ValueError("GOOGLE_API_KEY not set")
            model_id = self.supported_models["gemini"].get(model_name)
            return ChatGoogleGenerativeAI(model=model_id, google_api_key=api_key, temperature=temperature)

        else:
            raise ValueError(f"Unsupported model: {model_name}")

    def _parse_score(self, grade_text: str) -> tuple[int, str]:
        """
        Robustly parse the score and feedback from grader output.
        Tries multiple parsing strategies to avoid defaulting to a fallback score.
        """
        score = None
        feedback = grade_text

        # --- Strategy 1: Try JSON parsing (preferred format) ---
        # Look for JSON block in the response
        json_patterns = [
            r'```json\s*(.*?)\s*```',   # ```json ... ```
            r'```\s*(.*?)\s*```',        # ``` ... ```
            r'(\{[^{}]*"score"[^{}]*\})', # inline JSON with "score"
        ]
        for pattern in json_patterns:
            match = re.search(pattern, grade_text, re.DOTALL | re.IGNORECASE)
            if match:
                try:
                    data = json.loads(match.group(1))
                    if "score" in data:
                        score = int(data["score"])
                        feedback = data.get("feedback", grade_text)
                        return max(0, min(100, score)), feedback
                except (json.JSONDecodeError, ValueError, KeyError):
                    continue

        # --- Strategy 2: Look for SCORE: pattern (original format) ---
        score_patterns = [
            r'SCORE\s*:\s*(\d+)',
            r'Score\s*:\s*(\d+)',
            r'score\s*:\s*(\d+)',
            r'"score"\s*:\s*(\d+)',
            r'Overall\s+Score\s*:\s*(\d+)',
            r'Total\s+Score\s*:\s*(\d+)',
            r'Final\s+Score\s*:\s*(\d+)',
            r'(\d+)\s*/\s*100',            # e.g. "78/100"
            r'(\d+)\s+out\s+of\s+100',     # e.g. "78 out of 100"
        ]
        for pattern in score_patterns:
            match = re.search(pattern, grade_text, re.IGNORECASE)
            if match:
                try:
                    candidate = int(match.group(1))
                    if 0 <= candidate <= 100:
                        score = candidate
                        break
                except ValueError:
                    continue

        # --- Strategy 3: Find any standalone number between 0-100 near "score" ---
        if score is None:
            # Look for a number near keywords like score, grade, rating
            keyword_match = re.search(
                r'(?:score|grade|rating|total|overall)[^0-9]{0,30}(\d{1,3})',
                grade_text, re.IGNORECASE
            )
            if keyword_match:
                try:
                    candidate = int(keyword_match.group(1))
                    if 0 <= candidate <= 100:
                        score = candidate
                except ValueError:
                    pass

        # --- Extract feedback portion ---
        feedback_patterns = [
            r'FEEDBACK\s*:\s*(.*)',
            r'Feedback\s*:\s*(.*)',
            r'"feedback"\s*:\s*"(.*?)"',
        ]
        for pattern in feedback_patterns:
            match = re.search(pattern, grade_text, re.DOTALL | re.IGNORECASE)
            if match:
                feedback = match.group(1).strip()
                break

        if score is None:
            print(f"   ⚠️ WARNING: Could not parse score from grader output. Raw output snippet:")
            print(f"   {grade_text[:300]}...")
            # Last resort: try to find ANY number that looks like a score
            all_numbers = re.findall(r'\b(\d{2})\b', grade_text)
            for num_str in all_numbers:
                num = int(num_str)
                if 30 <= num <= 100:
                    print(f"   ⚠️ Using best-guess score: {num}")
                    score = num
                    break
            if score is None:
                score = 50  # True fallback - intentionally low to trigger revision
                print(f"   ⚠️ Falling back to default score: {score}")

        return max(0, min(100, score)), feedback

    def _build_graph(self) -> StateGraph:
        """Build the LangGraph workflow"""
        workflow = StateGraph(AgentState)

        # Add nodes
        workflow.add_node("tailor_resume", self.tailor_resume_node)
        workflow.add_node("grade_resume", self.grade_resume_node)
        workflow.add_node("revise_resume", self.revise_resume_node)

        # Set entry point
        workflow.set_entry_point("tailor_resume")

        # Add edges
        workflow.add_edge("tailor_resume", "grade_resume")
        workflow.add_conditional_edges(
            "grade_resume",
            self.should_revise_decision,
            {
                "revise": "revise_resume",
                "end": END
            }
        )
        workflow.add_edge("revise_resume", "grade_resume")

        return workflow.compile()

    def tailor_resume_node(self, state: AgentState) -> dict:
        """Node: Initial tailoring of the resume to the job posting"""
        print(f"\n🤖 [{state['model_name']}] Tailoring resume... (Initial pass)")

        llm = self._get_llm(state["model_name"], temperature=0.2)

        system_prompt = """You are an expert resume writer and career coach with 20 years of experience helping candidates land roles at top companies. Your task is to tailor a resume to a specific job posting.

INSTRUCTIONS:
1. Carefully analyze the job posting to identify: required skills, preferred qualifications, key technologies, industry terms, and the company's values/mission.
2. Rewrite each bullet point under each job/experience to directly address the job requirements. Use strong action verbs and quantify results wherever possible.
3. Reorder bullet points within each role so the most relevant accomplishments appear first.
4. Naturally incorporate keywords and phrases from the job posting into bullet points — do NOT stuff keywords unnaturally.
5. Adjust the skills section to prioritize skills mentioned in the job posting, while keeping other relevant skills.
6. Maintain absolute honesty — never fabricate experience, skills, or accomplishments. You may reframe existing experience to highlight relevance.
7. Keep the EXACT same sections as the original resume. DO NOT add a Summary, Profile, Objective, or Professional Summary section.
8. Keep the same general format, structure, and approximate length.
9. Write in a professional, human tone — avoid generic AI-sounding phrases like "leveraged cutting-edge" or "spearheaded innovative solutions."
10. For each bullet point, think: "Does this show the hiring manager I can do THIS specific job?" If not, rewrite it.

Return ONLY the tailored resume content. No preamble, no explanation, no commentary."""

        user_prompt = f"""<original_resume>
{state['original_resume']}
</original_resume>

<job_posting>
{state['job_posting']}
</job_posting>

Tailor this resume for the above job posting. Remember: same sections, no summary section, and make every bullet count for THIS specific role."""

        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_prompt)
        ]

        response = llm.invoke(messages)
        tailored_resume = response.content

        # Add to chat history
        new_messages = [
            HumanMessage(content=f"Tailor resume for: {state['job_title']}"),
            AIMessage(content=f"Tailored resume created ({len(tailored_resume)} characters)")
        ]

        return {
            "tailored_resume": tailored_resume,
            "messages": new_messages,
            "iteration": 1,
            "score_history": []
        }

    def grade_resume_node(self, state: AgentState) -> dict:
        """Node: Grade the tailored resume against the job posting"""
        print(f"\n📊 [{state['model_name']}] Grading tailored resume... (Iteration {state['iteration']}/{state.get('max_iterations', 3)})")

        llm = self._get_llm(state["model_name"], temperature=0)

        system_prompt = """You are an expert ATS (Applicant Tracking System) and hiring manager evaluator.

Grade the tailored resume against the job posting on a scale of 0-100. Be fair but rigorous.

GRADING RUBRIC:
- Keyword Match (25 points): Are key terms, technologies, and phrases from the job posting present in the resume?
- Relevant Experience (25 points): Does the candidate's experience directly address the job requirements?
- Skills Alignment (20 points): Do the listed skills match what the job asks for?
- ATS Optimization (15 points): Is the format clean, readable, and keyword-rich for ATS parsing?
- Impact & Achievements (15 points): Are accomplishments quantified with metrics and results?

IMPORTANT GRADING GUIDELINES:
- Do NOT penalize the resume for missing a Summary or Professional Summary section — many strong resumes omit this deliberately.
- Do NOT suggest adding new sections. Only evaluate what is present.
- Focus feedback on: missing keywords, weak bullet points that could be stronger, misalignment between experience and job requirements, and specific improvements to existing content.
- Be specific and actionable in feedback. Instead of "add more keywords," say exactly WHICH keywords are missing.
- A score of 85+ means the resume is well-optimized for this specific role.
- A score below 70 means significant gaps exist between the resume and job requirements.

You MUST respond in this EXACT JSON format and nothing else:
```json
{
  "score": <integer 0-100>,
  "keyword_match": {"score": <0-25>, "details": "<specific missing/present keywords>"},
  "relevant_experience": {"score": <0-25>, "details": "<specific alignment gaps or strengths>"},
  "skills_alignment": {"score": <0-20>, "details": "<specific skills gaps>"},
  "ats_optimization": {"score": <0-15>, "details": "<format and readability notes>"},
  "impact_achievements": {"score": <0-15>, "details": "<quantification and results notes>"},
  "feedback": "<consolidated actionable feedback — list the top 3-5 most impactful changes to make>",
  "missing_keywords": ["<keyword1>", "<keyword2>", "..."]
}
```"""

        user_prompt = f"""<job_posting>
{state['job_posting']}
</job_posting>

<tailored_resume>
{state['tailored_resume']}
</tailored_resume>

Grade this tailored resume against the job posting. Respond ONLY with the JSON format specified."""

        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_prompt)
        ]

        response = llm.invoke(messages)
        grade_text = response.content

        # Parse the score and feedback using robust parser
        score, feedback = self._parse_score(grade_text)

        # Try to extract structured details if JSON was returned
        missing_keywords = []
        try:
            json_match = re.search(r'```json\s*(.*?)\s*```', grade_text, re.DOTALL)
            if json_match:
                data = json.loads(json_match.group(1))
                missing_keywords = data.get("missing_keywords", [])
                # Build rich feedback from structured data
                parts = []
                for category in ["keyword_match", "relevant_experience", "skills_alignment", "ats_optimization", "impact_achievements"]:
                    if category in data and isinstance(data[category], dict):
                        cat_score = data[category].get("score", "?")
                        cat_details = data[category].get("details", "")
                        cat_label = category.replace("_", " ").title()
                        parts.append(f"**{cat_label} ({cat_score}):** {cat_details}")
                if "feedback" in data:
                    parts.append(f"\n**Top Changes:** {data['feedback']}")
                if missing_keywords:
                    parts.append(f"\n**Missing Keywords:** {', '.join(missing_keywords)}")
                if parts:
                    feedback = "\n\n".join(parts)
            else:
                # Try parsing without markdown fences
                data = json.loads(grade_text.strip())
                missing_keywords = data.get("missing_keywords", [])
        except (json.JSONDecodeError, AttributeError):
            pass

        print(f"   Score: {score}/100")
        if missing_keywords:
            print(f"   Missing keywords: {', '.join(missing_keywords[:5])}")

        # Add to chat history
        new_messages = [
            HumanMessage(content="Grade the tailored resume"),
            AIMessage(content=f"Score: {score}/100\n{feedback[:200]}...")
        ]

        return {
            "grade_score": score,
            "grade_feedback": feedback,
            "messages": new_messages,
            "score_history": [score]
        }

    def revise_resume_node(self, state: AgentState) -> dict:
        """Node: Revise resume based on grading feedback"""
        iteration = state["iteration"]
        max_iterations = state.get("max_iterations", 3)
        score_history = state.get("score_history", [])
        print(f"\n🔄 [{state['model_name']}] Revising resume based on feedback... (Iteration {iteration}/{max_iterations})")
        if score_history:
            print(f"   Score history: {' → '.join(str(s) for s in score_history)}")

        # Use slightly higher temperature for creative revision
        llm = self._get_llm(state["model_name"], temperature=0.3)

        system_prompt = f"""You are an expert resume writer performing revision #{iteration} of a tailored resume.

You received specific grading feedback below. Your job is to address EVERY criticism and improve the resume's score.

REVISION RULES:
1. Read each piece of feedback carefully and make a targeted fix for it.
2. Incorporate ALL missing keywords identified in the feedback — weave them naturally into existing bullet points.
3. Strengthen any weak bullet points mentioned — use stronger action verbs, add quantified metrics, and tie directly to job requirements.
4. Do NOT add any new sections. Keep ONLY the sections from the original resume.
5. DO NOT ADD a Summary, Profile, Objective, or Professional Summary section.
6. Maintain honesty — reframe existing experience to be more relevant, but never fabricate.
7. Write professionally and naturally — avoid AI-sounding phrases.
8. Keep the same general format, structure, and approximate length.
9. For each bullet point you revise, make it directly address a specific requirement from the job posting.
10. Prioritize the top feedback items — fix the biggest gaps first.

CRITICAL: The previous score was {state['grade_score']}/100. Your revision MUST address the specific feedback below to improve this score. Do not just rearrange words — make substantive improvements.

Return ONLY the revised resume content. No preamble, no explanation, no commentary."""

        user_prompt = f"""<original_resume>
{state['original_resume']}
</original_resume>

<current_tailored_resume>
{state['tailored_resume']}
</current_tailored_resume>

<job_posting>
{state['job_posting']}
</job_posting>

<grading_feedback>
Score: {state['grade_score']}/100

{state['grade_feedback']}
</grading_feedback>

Revise the tailored resume to address ALL the feedback above. Focus especially on:
1. Incorporating any missing keywords into existing bullet points
2. Strengthening the weakest bullet points identified
3. Better aligning experience descriptions with job requirements
4. Improving quantification of achievements where noted

Return ONLY the revised resume."""

        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_prompt)
        ]

        response = llm.invoke(messages)
        revised_resume = response.content

        new_iteration = iteration + 1

        # Add to chat history
        new_messages = [
            HumanMessage(content=f"Revise resume based on feedback (score was {state['grade_score']}/100)"),
            AIMessage(content=f"Revised resume created ({len(revised_resume)} characters) - Iteration {new_iteration}")
        ]

        print(f"   ✏️ Resume revised. Moving to re-grade... (Next: Iteration {new_iteration})")

        return {
            "tailored_resume": revised_resume,
            "messages": new_messages,
            "iteration": new_iteration
        }

    def should_revise_decision(self, state: AgentState) -> Literal["revise", "end"]:
        """Decision: Should we revise the resume or end?"""
        score = state["grade_score"]
        iteration = state.get("iteration", 1)
        max_iterations = state.get("max_iterations", 3)

        # End if score is good enough or max iterations reached
        if score >= 85:
            print(f"\n✅ Score {score}/100 meets threshold (>=85). Done! (Iterations: {iteration})")
            return "end"
        elif iteration >= max_iterations:
            print(f"\n⚠️ Max iterations reached ({iteration}/{max_iterations}). Final score: {score}/100")
            return "end"
        else:
            print(f"\n🔄 Score {score}/100 is below 85. Will revise... (Iteration {iteration}/{max_iterations})")
            return "revise"

    def run(self, original_resume: str, job_posting: str, job_title: str,
            model_name: str = "claude-sonnet-4", max_iterations: int = 3) -> dict:
        """Run the agent workflow"""

        initial_state = {
            "original_resume": original_resume,
            "job_posting": job_posting,
            "job_title": job_title,
            "model_name": model_name,
            "tailored_resume": "",
            "grade_score": 0,
            "grade_feedback": "",
            "messages": [],
            "iteration": 0,
            "max_iterations": max_iterations,
            "should_revise": True,
            "score_history": []
        }

        # Run the graph
        final_state = self.graph.invoke(initial_state)

        return final_state

    def get_chat_history(self, state: dict) -> list:
        """Get formatted chat history"""
        return state.get("messages", [])

    def save_result(self, state: dict, output_dir: str = "tailored_resumes") -> Path:
        """Save the tailored resume and grading report"""
        output_path = Path(output_dir)
        output_path.mkdir(exist_ok=True)

        # Create filename
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        safe_title = "".join(c for c in state["job_title"] if c.isalnum() or c in (' ', '-', '_')).strip()
        safe_title = safe_title.replace(' ', '_')[:50]
        model_short = state["model_name"].split('-')[0]

        # Save resume
        resume_filename = f"{timestamp}_{safe_title}_{model_short}.txt"
        resume_path = output_path / resume_filename

        with open(resume_path, 'w', encoding='utf-8') as f:
            f.write(state["tailored_resume"])

        # Save grading report
        report_filename = f"{timestamp}_{safe_title}_{model_short}_REPORT.txt"
        report_path = output_path / report_filename

        with open(report_path, 'w', encoding='utf-8') as f:
            f.write(f"RESUME TAILORING REPORT\n")
            f.write(f"=" * 80 + "\n\n")
            f.write(f"Job Title: {state['job_title']}\n")
            f.write(f"Model Used: {state['model_name']}\n")
            f.write(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
            f.write(f"Iterations: {state['iteration']}\n")
            score_history = state.get("score_history", [])
            if score_history:
                f.write(f"Score History: {' → '.join(str(s) for s in score_history)}\n")
            f.write(f"\nFINAL GRADE: {state['grade_score']}/100\n")
            f.write(f"=" * 80 + "\n\n")
            try:
                f.write(f"FEEDBACK:\n{state['grade_feedback']}\n\n")
            except:
                f.write(f"FEEDBACK:\n{state['grade_feedback'][0]['text']}\n\n")
            f.write(f"=" * 80 + "\n")
            f.write(f"Resume saved to: {resume_filename}\n")

        return resume_path, report_path


def main():
    """Interactive CLI for the resume agent"""
    print("\n" + "=" * 80)
    print("🎯 LANGGRAPH RESUME TAILORING AGENT with GRADING")
    print("=" * 80)

    # Initialize agent
    try:
        agent = ResumeAgent()
    except Exception as e:
        print(f"\n❌ Error initializing agent: {e}")
        print("\nMake sure you have set the appropriate API keys:")
        print("  export ANTHROPIC_API_KEY='...'")
        print("  export OPENAI_API_KEY='...'")
        print("  export GOOGLE_API_KEY='...'")
        return

    # Display available models
    print("\n📋 Available Models:")
    print("\nAnthropic:")
    for name in agent.supported_models["anthropic"].keys():
        print(f"  - {name}")
    print("\nOpenAI:")
    for name in agent.supported_models["openai"].keys():
        print(f"  - {name}")
    print("\nGoogle:")
    for name in agent.supported_models["gemini"].keys():
        print(f"  - {name}")

    # Get base resume
    print("\n" + "-" * 80)
    print("\n📄 Load your base resume")
    resume_path = input("Enter path to your resume file: ").strip()

    try:
        with open(resume_path, 'r', encoding='utf-8') as f:
            original_resume = f.read()
        print(f"✅ Resume loaded ({len(original_resume)} characters)")
    except Exception as e:
        print(f"❌ Error loading resume: {e}")
        return

    # Main loop
    while True:
        print("\n" + "=" * 80)
        print("\n🎯 NEW JOB APPLICATION")

        # Get job posting
        print("\n1. Load job posting from file")
        print("2. Paste job posting")
        print("3. Quit")

        choice = input("\nChoice (1/2/3): ").strip()

        if choice == "3":
            print("\n👋 Goodbye!")
            break

        job_posting = None
        if choice == "1":
            job_path = input("Enter path to job posting file: ").strip()
            try:
                with open(job_path, 'r', encoding='utf-8') as f:
                    job_posting = f.read()
            except Exception as e:
                print(f"❌ Error: {e}")
                continue
        elif choice == "2":
            print("\nPaste job posting (Ctrl+D or Ctrl+Z when done):")
            lines = []
            try:
                while True:
                    lines.append(input())
            except EOFError:
                job_posting = "\n".join(lines)
        else:
            print("Invalid choice")
            continue

        if not job_posting:
            print("No job posting provided")
            continue

        # Get job title
        job_title = input("\nEnter job title (for filename): ").strip() or "Position"

        # Select model
        print("\n🤖 Select Model:")
        print("1. claude-sonnet-4 (recommended)")
        print("2. claude-opus-4")
        print("3. gpt-4o")
        print("4. gpt-4o-mini")
        print("5. gemini-2.5-flash")

        model_choice = input("\nChoice (1-5, or press Enter for default): ").strip()

        model_map = {
            "1": "claude-sonnet-4",
            "2": "claude-opus-4",
            "3": "gpt-4o",
            "4": "gpt-4o-mini",
            "5": "gemini-2.5-flash",
            "": "claude-sonnet-4"
        }

        model_name = model_map.get(model_choice, "claude-sonnet-4")

        # Set max iterations
        max_iter = input("\nMax revision iterations (default 3): ").strip()
        max_iterations = int(max_iter) if max_iter.isdigit() else 3

        # Run the agent
        print("\n" + "=" * 80)
        print(f"🚀 Running agent with {model_name}")
        print("=" * 80)

        try:
            final_state = agent.run(
                original_resume=original_resume,
                job_posting=job_posting,
                job_title=job_title,
                model_name=model_name,
                max_iterations=max_iterations
            )

            # Save results
            resume_path, report_path = agent.save_result(final_state)

            print("\n" + "=" * 80)
            print("✅ SUCCESS!")
            print("=" * 80)
            print(f"\n📄 Tailored Resume: {resume_path}")
            print(f"📊 Grading Report: {report_path}")
            print(f"\n🎯 Final Score: {final_state['grade_score']}/100")
            print(f"🔄 Iterations: {final_state['iteration']}")
            score_history = final_state.get("score_history", [])
            if score_history:
                print(f"📈 Score History: {' → '.join(str(s) for s in score_history)}")

            # Show feedback summary
            print(f"\n💬 Feedback Summary:")
            feedback_lines = final_state['grade_feedback'].split('\n')[:5]
            for line in feedback_lines:
                if line.strip():
                    print(f"   {line}")

            # Offer to view full report
            view = input("\nView full grading report? (y/n): ").strip().lower()
            if view == 'y':
                with open(report_path, 'r', encoding='utf-8') as f:
                    print("\n" + f.read())

        except Exception as e:
            print(f"\n❌ Error running agent: {e}")
            import traceback
            traceback.print_exc()

        # Continue?
        cont = input("\n\nTailor resume for another job? (y/n): ").strip().lower()
        if cont != 'y':
            print("\n👋 Thanks for using the Resume Tailoring Agent!")
            break


if __name__ == "__main__":
    main()







# #!/usr/bin/env python3
# """
# LangGraph Resume Tailoring Agent with Grading
# Multi-model support (Anthropic, OpenAI, Gemini) with chat history
# """

# import os
# import json
# from datetime import datetime
# from pathlib import Path
# from typing import TypedDict, Annotated, Literal
# from operator import add

# from langgraph.graph import StateGraph, END
# from langchain_anthropic import ChatAnthropic
# from langchain_openai import ChatOpenAI
# from langchain_google_genai import ChatGoogleGenerativeAI
# from langchain_core.messages import HumanMessage, AIMessage, SystemMessage

# from dotenv import load_dotenv

# # Load variables from .env file
# load_dotenv()


# # State definition
# class AgentState(TypedDict):
#     """State for the resume tailoring agent"""
#     # Input
#     original_resume: str
#     job_posting: str
#     job_title: str
#     model_name: str
    
#     # Processing
#     tailored_resume: str
#     grade_score: int
#     grade_feedback: str
    
#     # Chat history
#     messages: Annotated[list, add]
    
#     # Control flow
#     iteration: int
#     max_iterations: int
#     should_revise: bool


# class ResumeAgent:
#     """LangGraph-based resume tailoring agent with multi-model support"""
    
#     def __init__(self):
#         self.supported_models = {
#             "anthropic": {
#                 "claude-sonnet-4": "claude-sonnet-4-20250514",
#                 "claude-opus-4": "claude-opus-4-20250514",
#                 "claude-haiku-4": "claude-haiku-4-20250514"
#             },
#             "openai": {
#                 "gpt-5.2": "gpt-5.2",
#                 "gpt-5-mini-2025-08-07":"gpt-5-mini-2025-08-07",
#                 "gpt-4o": "gpt-4o",
#                 "gpt-4o-mini": "gpt-4o-mini",
#                 "gpt-4-turbo": "gpt-4-turbo"
#             },
#             "gemini": {
#                 "gemini-2.5-flash":"gemini-2.5-flash",
#                 "gemini-3-flash-preview":"gemini-3-flash-preview",
#                 "gemini-2.0-flash": "gemini-2.0-flash-exp",
#                 "gemini-1.5-pro": "gemini-1.5-pro",
#                 "gemini-1.5-flash": "gemini-1.5-flash"
#             }
#         }
        
#         # Build the graph
#         self.graph = self._build_graph()
        
#     def _get_llm(self, model_name: str):
#         """Get the appropriate LLM based on model name"""
#         if model_name.startswith("claude"):
#             api_key = os.environ.get("ANTHROPIC_API_KEY")
#             if not api_key:
#                 raise ValueError("ANTHROPIC_API_KEY not set")
#             model_id = self.supported_models["anthropic"].get(model_name)
#             return ChatAnthropic(model=model_id, api_key=api_key, temperature=0)
            
#         elif model_name.startswith("gpt"):
#             api_key = os.environ.get("OPENAI_API_KEY")
#             if not api_key:
#                 raise ValueError("OPENAI_API_KEY not set")
#             model_id = self.supported_models["openai"].get(model_name)
#             return ChatOpenAI(model=model_id, api_key=api_key, temperature=0)
            
#         elif model_name.startswith("gemini"):
#             api_key = os.environ.get("GOOGLE_API_KEY")
#             if not api_key:
#                 raise ValueError("GOOGLE_API_KEY not set")
#             model_id = self.supported_models["gemini"].get(model_name)
#             return ChatGoogleGenerativeAI(model=model_id, google_api_key=api_key, temperature=0)
        
#         else:
#             raise ValueError(f"Unsupported model: {model_name}")
    
#     def _build_graph(self) -> StateGraph:
#         """Build the LangGraph workflow"""
#         workflow = StateGraph(AgentState)
        
#         # Add nodes
#         workflow.add_node("tailor_resume", self.tailor_resume_node)
#         workflow.add_node("grade_resume", self.grade_resume_node)
#         workflow.add_node("revise_resume", self.revise_resume_node)
        
#         # Set entry point
#         workflow.set_entry_point("tailor_resume")
        
#         # Add edges
#         workflow.add_edge("tailor_resume", "grade_resume")
#         workflow.add_conditional_edges(
#             "grade_resume",
#             self.should_revise_decision,
#             {
#                 "revise": "revise_resume",
#                 "end": END
#             }
#         )
#         workflow.add_edge("revise_resume", "grade_resume")
        
#         return workflow.compile()
    
#     def tailor_resume_node(self, state: AgentState) -> dict:
#         """Node: Initial tailoring of the resume to the job posting"""
#         print(f"\n🤖 [{state['model_name']}] Tailoring resume... (Initial pass)")
        
#         llm = self._get_llm(state["model_name"])
        
#         system_prompt = """You are an expert resume writer and career coach. Your task is to tailor a resume to a specific job posting.

# Analyze the key requirements, skills, and keywords in the job posting, then optimize the resume by:
# 1. Reordering and emphasizing relevant experience and skills
# 2. Adjusting the objective of each bullet point to align with the role
# 3. Highlighting accomplishments that match the job requirements
# 4. Incorporating relevant keywords naturally throughout
# 5. Maintaining honesty - never fabricate experience or skills
# 6. Keep the same structure/sections DO NOT add any additional sections.
# 7. DO NOT ADD A SUMMARY OR PROFESSIONAL SUMMARY SECTION THIS IS VERY IMPORTANT KEEP SAME SECTIONS ONLY!
# 8. Ensure something is rewritten in a positive way and ensure output does not seem like it was written by AI
# 9. ENSURE NO ADDITIONAL SECTION IS WRITTEN!
# 10. Take your time with the revision.

# Keep the same general format, structure, and Length, but optimize content for this specific role. Make it ATS-friendly with relevant keywords.

# Return ONLY the tailored resume content, no preamble or explanation or summary section."""
        
#         user_prompt = f"""<original_resume>
# {state['original_resume']}
# </original_resume>

# <job_posting>
# {state['job_posting']}
# </job_posting>

# Tailor this resume for the job posting."""
        
#         messages = [
#             SystemMessage(content=system_prompt),
#             HumanMessage(content=user_prompt)
#         ]
        
#         response = llm.invoke(messages)
#         tailored_resume = response.content
        
#         # Add to chat history
#         new_messages = [
#             HumanMessage(content=f"Tailor resume for: {state['job_title']}"),
#             AIMessage(content=f"Tailored resume created ({len(tailored_resume)} characters)")
#         ]
        
#         return {
#             "tailored_resume": tailored_resume,
#             "messages": new_messages,
#             "iteration": 1
#         }
    
#     def grade_resume_node(self, state: AgentState) -> dict:
#         """Node: Grade the tailored resume against the job posting"""
#         print(f"\n📊 [{state['model_name']}] Grading tailored resume... (Iteration {state['iteration']}/{state.get('max_iterations', 3)})")
        
#         llm = self._get_llm(state["model_name"])
        
#         system_prompt = """You are an expert ATS (Applicant Tracking System) and hiring manager evaluator. 

# Grade the tailored resume against the job posting on a scale of 0-100 based on:
# 1. Keyword match (25 points) - Presence of key terms from job posting
# 2. Relevant experience (25 points) - How well experience aligns with requirements
# 3. Skills alignment (20 points) - Match between candidate skills and job needs
# 4. ATS optimization (15 points) - Format, keywords, readability
# 5. Impact and achievements (15 points) - Quantified results and accomplishments

# Be specific in your feedback about what needs to change. Point out missing keywords, 
# weak bullet points, and concrete suggestions for improvement.

# Return your response in this EXACT format:
# SCORE: [number 0-100]
# FEEDBACK: [detailed feedback on strengths and areas for improvement]"""
        
#         user_prompt = f"""<job_posting>
# {state['job_posting']}
# </job_posting>

# <tailored_resume>
# {state['tailored_resume']}
# </tailored_resume>

# Grade this tailored resume against the job posting."""
        
#         messages = [
#             SystemMessage(content=system_prompt),
#             HumanMessage(content=user_prompt)
#         ]
        
#         response = llm.invoke(messages)
#         grade_text = response.content
        
#         # Parse the score and feedback
#         try:
#             score_line = [line for line in grade_text.split('\n') if line.startswith('SCORE:')][0]
#             score = int(score_line.split(':')[1].strip())
            
#             feedback_start = grade_text.find('FEEDBACK:')
#             feedback = grade_text[feedback_start + 9:].strip()
#         except:
#             score = 70  # Default if parsing fails
#             feedback = grade_text
        
#         print(f"   Score: {score}/100")
        
#         # Add to chat history
#         new_messages = [
#             HumanMessage(content="Grade the tailored resume"),
#             AIMessage(content=f"Score: {score}/100\n{feedback[:200]}...")
#         ]
        
#         return {
#             "grade_score": score,
#             "grade_feedback": feedback,
#             "messages": new_messages
#         }
    
#     def revise_resume_node(self, state: AgentState) -> dict:
#         """Node: Revise resume based on grading feedback"""
#         iteration = state["iteration"]
#         max_iterations = state.get("max_iterations", 3)
#         print(f"\n🔄 [{state['model_name']}] Revising resume based on feedback... (Iteration {iteration}/{max_iterations})")
        
#         llm = self._get_llm(state["model_name"])
        
#         system_prompt = """You are an expert resume writer. You have received feedback on a tailored resume.
# Your job is to revise the resume to address EVERY piece of feedback and improve the score.

# Rules:
# 1. Address each specific criticism in the feedback
# 2. Incorporate any missing keywords mentioned in the feedback
# 3. Strengthen weak bullet points as identified
# 4. Do NOT add any new sections - keep only the sections from the original resume
# 5. DO NOT ADD A SUMMARY OR PROFESSIONAL SUMMARY SECTION
# 6. Maintain honesty - never fabricate experience or skills
# 7. Ensure the rewrite sounds professional and human, not AI-generated
# 8. Keep the same general format and structure
# 9. Rewrite what you feel would be best to be a top candidate for position base on what user would most likely have done at position.

# Return ONLY the revised resume content, no preamble or explanation."""
        
#         user_prompt = f"""<original_resume>
# {state['original_resume']}
# </original_resume>

# <current_tailored_resume>
# {state['tailored_resume']}
# </current_tailored_resume>

# <job_posting>
# {state['job_posting']}
# </job_posting>

# <grading_feedback>
# Score: {state['grade_score']}/100
# {state['grade_feedback']}
# </grading_feedback>

# Revise the tailored resume to address ALL the feedback above and improve the score. Focus especially on the weaknesses identified."""
        
#         messages = [
#             SystemMessage(content=system_prompt),
#             HumanMessage(content=user_prompt)
#         ]
        
#         response = llm.invoke(messages)
#         revised_resume = response.content
        
#         new_iteration = iteration + 1
        
#         # Add to chat history
#         new_messages = [
#             HumanMessage(content=f"Revise resume based on feedback (score was {state['grade_score']}/100)"),
#             AIMessage(content=f"Revised resume created ({len(revised_resume)} characters) - Iteration {new_iteration}")
#         ]
        
#         print(f"   ✏️ Resume revised. Moving to re-grade... (Next: Iteration {new_iteration})")
        
#         return {
#             "tailored_resume": revised_resume,
#             "messages": new_messages,
#             "iteration": new_iteration
#         }
    
#     def should_revise_decision(self, state: AgentState) -> Literal["revise", "end"]:
#         """Decision: Should we revise the resume or end?"""
#         score = state["grade_score"]
#         iteration = state.get("iteration", 1)
#         max_iterations = state.get("max_iterations", 3)
        
#         # End if score is good enough or max iterations reached
#         if score >= 85:
#             print(f"\n✅ Score {score}/100 meets threshold (>=85). Done! (Iterations: {iteration})")
#             return "end"
#         elif iteration >= max_iterations:
#             print(f"\n⚠️ Max iterations reached ({iteration}/{max_iterations}). Final score: {score}/100")
#             return "end"
#         else:
#             print(f"\n🔄 Score {score}/100 is below 85. Will revise... (Iteration {iteration}/{max_iterations})")
#             return "revise"
    
#     def run(self, original_resume: str, job_posting: str, job_title: str, 
#             model_name: str = "claude-sonnet-4", max_iterations: int = 3) -> dict:
#         """Run the agent workflow"""
        
#         initial_state = {
#             "original_resume": original_resume,
#             "job_posting": job_posting,
#             "job_title": job_title,
#             "model_name": model_name,
#             "tailored_resume": "",
#             "grade_score": 0,
#             "grade_feedback": "",
#             "messages": [],
#             "iteration": 0,
#             "max_iterations": max_iterations,
#             "should_revise": True
#         }
        
#         # Run the graph
#         final_state = self.graph.invoke(initial_state)
        
#         return final_state
    
#     def get_chat_history(self, state: dict) -> list:
#         """Get formatted chat history"""
#         return state.get("messages", [])
    
#     def save_result(self, state: dict, output_dir: str = "tailored_resumes") -> Path:
#         """Save the tailored resume and grading report"""
#         output_path = Path(output_dir)
#         output_path.mkdir(exist_ok=True)
        
#         # Create filename
#         timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
#         safe_title = "".join(c for c in state["job_title"] if c.isalnum() or c in (' ', '-', '_')).strip()
#         safe_title = safe_title.replace(' ', '_')[:50]
#         model_short = state["model_name"].split('-')[0]
        
#         # Save resume
#         resume_filename = f"{timestamp}_{safe_title}_{model_short}.txt"
#         resume_path = output_path / resume_filename
        
#         with open(resume_path, 'w', encoding='utf-8') as f:
#             f.write(state["tailored_resume"])
        
#         # Save grading report
#         report_filename = f"{timestamp}_{safe_title}_{model_short}_REPORT.txt"
#         report_path = output_path / report_filename
        
#         with open(report_path, 'w', encoding='utf-8') as f:
#             f.write(f"RESUME TAILORING REPORT\n")
#             f.write(f"=" * 80 + "\n\n")
#             f.write(f"Job Title: {state['job_title']}\n")
#             f.write(f"Model Used: {state['model_name']}\n")
#             f.write(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
#             f.write(f"Iterations: {state['iteration']}\n\n")
#             f.write(f"FINAL GRADE: {state['grade_score']}/100\n")
#             f.write(f"=" * 80 + "\n\n")
#             try:
#                 f.write(f"FEEDBACK:\n{state['grade_feedback']}\n\n")
#             except:
#                 f.write(f"FEEDBACK:\n{state['grade_feedback'][0]['text']}\n\n")
#             f.write(f"=" * 80 + "\n")
#             f.write(f"Resume saved to: {resume_filename}\n")
        
#         return resume_path, report_path


# def main():
#     """Interactive CLI for the resume agent"""
#     print("\n" + "="*80)
#     print("🎯 LANGGRAPH RESUME TAILORING AGENT with GRADING")
#     print("="*80)
    
#     # Initialize agent
#     try:
#         agent = ResumeAgent()
#     except Exception as e:
#         print(f"\n❌ Error initializing agent: {e}")
#         print("\nMake sure you have set the appropriate API keys:")
#         print("  export ANTHROPIC_API_KEY='...'")
#         print("  export OPENAI_API_KEY='...'")
#         print("  export GOOGLE_API_KEY='...'")
#         return
    
#     # Display available models
#     print("\n📋 Available Models:")
#     print("\nAnthropic:")
#     for name in agent.supported_models["anthropic"].keys():
#         print(f"  - {name}")
#     print("\nOpenAI:")
#     for name in agent.supported_models["openai"].keys():
#         print(f"  - {name}")
#     print("\nGoogle:")
#     for name in agent.supported_models["gemini"].keys():
#         print(f"  - {name}")
    
#     # Get base resume
#     print("\n" + "-"*80)
#     print("\n📄 Load your base resume")
#     resume_path = input("Enter path to your resume file: ").strip()
    
#     try:
#         with open(resume_path, 'r', encoding='utf-8') as f:
#             original_resume = f.read()
#         print(f"✅ Resume loaded ({len(original_resume)} characters)")
#     except Exception as e:
#         print(f"❌ Error loading resume: {e}")
#         return
    
#     # Main loop
#     while True:
#         print("\n" + "="*80)
#         print("\n🎯 NEW JOB APPLICATION")
        
#         # Get job posting
#         print("\n1. Load job posting from file")
#         print("2. Paste job posting")
#         print("3. Quit")
        
#         choice = input("\nChoice (1/2/3): ").strip()
        
#         if choice == "3":
#             print("\n👋 Goodbye!")
#             break
        
#         job_posting = None
#         if choice == "1":
#             job_path = input("Enter path to job posting file: ").strip()
#             try:
#                 with open(job_path, 'r', encoding='utf-8') as f:
#                     job_posting = f.read()
#             except Exception as e:
#                 print(f"❌ Error: {e}")
#                 continue
#         elif choice == "2":
#             print("\nPaste job posting (Ctrl+D or Ctrl+Z when done):")
#             lines = []
#             try:
#                 while True:
#                     lines.append(input())
#             except EOFError:
#                 job_posting = "\n".join(lines)
#         else:
#             print("Invalid choice")
#             continue
        
#         if not job_posting:
#             print("No job posting provided")
#             continue
        
#         # Get job title
#         job_title = input("\nEnter job title (for filename): ").strip() or "Position"
        
#         # Select model
#         print("\n🤖 Select Model:")
#         print("1. claude-sonnet-4 (recommended)")
#         print("2. claude-opus-4")
#         print("3. gpt-4o")
#         print("4. gpt-4o-mini")
#         print("5. gemini-2.0-flash")
        
#         model_choice = input("\nChoice (1-5, or press Enter for default): ").strip()
        
#         model_map = {
#             "1": "claude-sonnet-4",
#             "2": "claude-opus-4",
#             "3": "gpt-4o",
#             "4": "gpt-4o-mini",
#             "5": "gemini-2.0-flash",
#             "": "claude-sonnet-4"
#         }
        
#         model_name = model_map.get(model_choice, "claude-sonnet-4")
        
#         # Set max iterations
#         max_iter = input("\nMax revision iterations (default 3): ").strip()
#         max_iterations = int(max_iter) if max_iter.isdigit() else 3
        
#         # Run the agent
#         print("\n" + "="*80)
#         print(f"🚀 Running agent with {model_name}")
#         print("="*80)
        
#         try:
#             final_state = agent.run(
#                 original_resume=original_resume,
#                 job_posting=job_posting,
#                 job_title=job_title,
#                 model_name=model_name,
#                 max_iterations=max_iterations
#             )
            
#             # Save results
#             resume_path, report_path = agent.save_result(final_state)
            
#             print("\n" + "="*80)
#             print("✅ SUCCESS!")
#             print("="*80)
#             print(f"\n📄 Tailored Resume: {resume_path}")
#             print(f"📊 Grading Report: {report_path}")
#             print(f"\n🎯 Final Score: {final_state['grade_score']}/100")
#             print(f"🔄 Iterations: {final_state['iteration']}")
            
#             # Show feedback summary
#             print(f"\n💬 Feedback Summary:")
#             feedback_lines = final_state['grade_feedback'].split('\n')[:3]
#             for line in feedback_lines:
#                 print(f"   {line}")
            
#             # Offer to view full report
#             view = input("\nView full grading report? (y/n): ").strip().lower()
#             if view == 'y':
#                 with open(report_path, 'r', encoding='utf-8') as f:
#                     print("\n" + f.read())
            
#         except Exception as e:
#             print(f"\n❌ Error running agent: {e}")
#             import traceback
#             traceback.print_exc()
        
#         # Continue?
#         cont = input("\n\nTailor resume for another job? (y/n): ").strip().lower()
#         if cont != 'y':
#             print("\n👋 Thanks for using the Resume Tailoring Agent!")
#             break


# if __name__ == "__main__":
#     main()




# #!/usr/bin/env python3
# """
# LangGraph Resume Tailoring Agent with Grading
# Multi-model support (Anthropic, OpenAI, Gemini) with chat history
# """

# import os
# import json
# from datetime import datetime
# from pathlib import Path
# from typing import TypedDict, Annotated, Literal
# from operator import add

# from langgraph.graph import StateGraph, END
# from langchain_anthropic import ChatAnthropic
# from langchain_openai import ChatOpenAI
# from langchain_google_genai import ChatGoogleGenerativeAI
# from langchain_core.messages import HumanMessage, AIMessage, SystemMessage

# from dotenv import load_dotenv

# # Load variables from .env file
# load_dotenv()


# # State definition
# class AgentState(TypedDict):
#     """State for the resume tailoring agent"""
#     # Input
#     original_resume: str
#     job_posting: str
#     job_title: str
#     model_name: str
    
#     # Processing
#     tailored_resume: str
#     grade_score: int
#     grade_feedback: str
    
#     # Chat history
#     messages: Annotated[list, add]
    
#     # Control flow
#     iteration: int
#     max_iterations: int
#     should_revise: bool


# class ResumeAgent:
#     """LangGraph-based resume tailoring agent with multi-model support"""
    
#     def __init__(self):
#         self.supported_models = {
#             "anthropic": {
#                 "claude-sonnet-4": "claude-sonnet-4-20250514",
#                 "claude-opus-4": "claude-opus-4-20250514",
#                 "claude-haiku-4": "claude-haiku-4-20250514"
#             },
#             "openai": {
#                 "gpt-5.2": "gpt-5.2",
#                 "gpt-5-mini-2025-08-07":"gpt-5-mini-2025-08-07",
#                 "gpt-4o": "gpt-4o",
#                 "gpt-4o-mini": "gpt-4o-mini",
#                 "gpt-4-turbo": "gpt-4-turbo"
#             },
#             "gemini": {
#                 "gemini-2.5-flash":"gemini-2.5-flash",
#                 "gemini-3-flash-preview":"gemini-3-flash-preview",
#                 "gemini-2.0-flash": "gemini-2.0-flash-exp",
#                 "gemini-1.5-pro": "gemini-1.5-pro",
#                 "gemini-1.5-flash": "gemini-1.5-flash"
#             }
#         }
        
#         # Build the graph
#         self.graph = self._build_graph()
        
#     def _get_llm(self, model_name: str):
#         """Get the appropriate LLM based on model name"""
#         if model_name.startswith("claude"):
#             api_key = os.environ.get("ANTHROPIC_API_KEY")
#             if not api_key:
#                 raise ValueError("ANTHROPIC_API_KEY not set")
#             model_id = self.supported_models["anthropic"].get(model_name)
#             return ChatAnthropic(model=model_id, api_key=api_key, temperature=0)
            
#         elif model_name.startswith("gpt"):
#             api_key = os.environ.get("OPENAI_API_KEY")
#             if not api_key:
#                 raise ValueError("OPENAI_API_KEY not set")
#             model_id = self.supported_models["openai"].get(model_name)
#             return ChatOpenAI(model=model_id, api_key=api_key, temperature=0)
            
#         elif model_name.startswith("gemini"):
#             api_key = os.environ.get("GOOGLE_API_KEY")
#             if not api_key:
#                 raise ValueError("GOOGLE_API_KEY not set")
#             model_id = self.supported_models["gemini"].get(model_name)
#             return ChatGoogleGenerativeAI(model=model_id, google_api_key=api_key, temperature=0)
        
#         else:
#             raise ValueError(f"Unsupported model: {model_name}")
    
#     def _build_graph(self) -> StateGraph:
#         """Build the LangGraph workflow"""
#         workflow = StateGraph(AgentState)
        
#         # Add nodes
#         workflow.add_node("tailor_resume", self.tailor_resume_node)
#         workflow.add_node("grade_resume", self.grade_resume_node)
#         workflow.add_node("revise_resume", self.revise_resume_node)
        
#         # Set entry point
#         workflow.set_entry_point("tailor_resume")
        
#         # Add edges
#         workflow.add_edge("tailor_resume", "grade_resume")
#         workflow.add_conditional_edges(
#             "grade_resume",
#             self.should_revise_decision,
#             {
#                 "revise": "revise_resume",
#                 "end": END
#             }
#         )
#         workflow.add_edge("revise_resume", "grade_resume")
        
#         return workflow.compile()
    
#     def tailor_resume_node(self, state: AgentState) -> dict:
#         """Node: Tailor the resume to the job posting"""
#         print(f"\n🤖 [{state['model_name']}] Tailoring resume... (Iteration {state.get('iteration', 1)})")
        
#         llm = self._get_llm(state["model_name"])
        
#         # Build the prompt
#         if state.get("iteration", 1) == 1:
#             system_prompt = """You are an expert resume writer and career coach. Your task is to tailor a resume to a specific job posting.

# Analyze the key requirements, skills, and keywords in the job posting, then optimize the resume by:
# 1. Reordering and emphasizing relevant experience and skills
# 2. Adjusting the objective of each bullet point to align with the role
# 3. Highlighting accomplishments that match the job requirements
# 4. Incorporating relevant keywords naturally throughout
# 5. Maintaining honesty - never fabricate experience or skills
# 6. Keep the same structure/sections DO NOT add any additional sections.
# 7. DO NOT ADD A SUMMARY OR PROFESSIONAL SUMMARY SECTION THIS IS VERY IMPORTANT KEEP SAME SECTIONS ONLY!
# 8. Ensure something is rewritten in a positive way and ensure output does not seem like it was written by AI
# 9. ENSURE NO ADDITIONAL SECTION IS WRITTEN!
# 10. Take your time with the revision.

# Keep the same general format, structure, and Length, but optimize content for this specific role. Make it ATS-friendly with relevant keywords.

# Return ONLY the tailored resume content, no preamble or explanation or summary section."""
            
#             user_prompt = f"""<original_resume>
# {state['original_resume']}
# </original_resume>

# <job_posting>
# {state['job_posting']}
# </job_posting>

# Tailor this resume for the job posting."""
        
#         else:
#             # Revision based on feedback
#             system_prompt = """You are an expert resume writer. Revise the resume based on the feedback provided to better match the job posting. Revise only what user has provided and rewrite wording to assist user. Do not add any additional sections, keep only what user has. DO NOT INCLUDE ADDITIONAL SECTIONS. Ensure a professional non-AI sounding rewrite."""
            
#             user_prompt = f"""<original_resume>
# {state['original_resume']}
# </original_resume>

# <current_tailored_resume>
# {state['tailored_resume']}
# </current_tailored_resume>

# <job_posting>
# {state['job_posting']}
# </job_posting>

# <feedback>
# Score: {state['grade_score']}/100
# {state['grade_feedback']}
# </feedback>

# Revise the tailored resume to address the feedback and improve the score."""
        
#         messages = [
#             SystemMessage(content=system_prompt),
#             HumanMessage(content=user_prompt)
#         ]
        
#         response = llm.invoke(messages)
#         tailored_resume = response.content
        
#         # Add to chat history
#         new_messages = [
#             HumanMessage(content=f"Tailor resume for: {state['job_title']}"),
#             AIMessage(content=f"Tailored resume created ({len(tailored_resume)} characters)")
#         ]
        
#         return {
#             "tailored_resume": tailored_resume,
#             "messages": new_messages,
#             "iteration": state.get("iteration", 0) + 1
#         }
    
#     def grade_resume_node(self, state: AgentState) -> dict:
#         """Node: Grade the tailored resume against the job posting"""
#         print(f"\n📊 [{state['model_name']}] Grading tailored resume...")
        
#         llm = self._get_llm(state["model_name"])
        
#         system_prompt = """You are an expert ATS (Applicant Tracking System) and hiring manager evaluator. 

# Grade the tailored resume against the job posting on a scale of 0-100 based on:
# 1. Keyword match (25 points) - Presence of key terms from job posting
# 2. Relevant experience (25 points) - How well experience aligns with requirements
# 3. Skills alignment (20 points) - Match between candidate skills and job needs
# 4. ATS optimization (15 points) - Format, keywords, readability
# 5. Impact and achievements (15 points) - Quantified results and accomplishments

# Return your response in this EXACT format:
# SCORE: [number 0-100]
# FEEDBACK: [detailed feedback on strengths and areas for improvement]"""
        
#         user_prompt = f"""<job_posting>
# {state['job_posting']}
# </job_posting>

# <tailored_resume>
# {state['tailored_resume']}
# </tailored_resume>

# Grade this tailored resume against the job posting."""
        
#         messages = [
#             SystemMessage(content=system_prompt),
#             HumanMessage(content=user_prompt)
#         ]
        
#         response = llm.invoke(messages)
#         grade_text = response.content
        
#         # Parse the score and feedback
#         try:
#             score_line = [line for line in grade_text.split('\n') if line.startswith('SCORE:')][0]
#             score = int(score_line.split(':')[1].strip())
            
#             feedback_start = grade_text.find('FEEDBACK:')
#             feedback = grade_text[feedback_start + 9:].strip()
#         except:
#             score = 70  # Default if parsing fails
#             feedback = grade_text
        
#         print(f"   Score: {score}/100")
        
#         # Add to chat history
#         new_messages = [
#             HumanMessage(content="Grade the tailored resume"),
#             AIMessage(content=f"Score: {score}/100\n{feedback[:200]}...")
#         ]
        
#         return {
#             "grade_score": score,
#             "grade_feedback": feedback,
#             "messages": new_messages
#         }
    
#     def revise_resume_node(self, state: AgentState) -> dict:
#         """Node: Revise resume based on feedback"""
#         print(f"\n🔄 [{state['model_name']}] Revising resume based on feedback...")
        
#         # This node delegates back to tailor_resume_node via iteration
#         return {}
    
#     def should_revise_decision(self, state: AgentState) -> Literal["revise", "end"]:
#         """Decision: Should we revise the resume or end?"""
#         score = state["grade_score"]
#         iteration = state.get("iteration", 1)
#         max_iterations = state.get("max_iterations", 3)
        
#         # End if score is good enough or max iterations reached
#         if score >= 85 or iteration >= max_iterations:
#             print(f"\n✅ Final score: {score}/100 (Iterations: {iteration})")
#             return "end"
#         else:
#             print(f"\n🔄 Score {score}/100 is below 85. Revising... (Iteration {iteration}/{max_iterations})")
#             return "revise"
    
#     def run(self, original_resume: str, job_posting: str, job_title: str, 
#             model_name: str = "claude-sonnet-4", max_iterations: int = 3) -> dict:
#         """Run the agent workflow"""
        
#         initial_state = {
#             "original_resume": original_resume,
#             "job_posting": job_posting,
#             "job_title": job_title,
#             "model_name": model_name,
#             "tailored_resume": "",
#             "grade_score": 0,
#             "grade_feedback": "",
#             "messages": [],
#             "iteration": 0,
#             "max_iterations": max_iterations,
#             "should_revise": True
#         }
        
#         # Run the graph
#         final_state = self.graph.invoke(initial_state)
        
#         return final_state
    
#     def get_chat_history(self, state: dict) -> list:
#         """Get formatted chat history"""
#         return state.get("messages", [])
    
#     def save_result(self, state: dict, output_dir: str = "tailored_resumes") -> Path:
#         """Save the tailored resume and grading report"""
#         output_path = Path(output_dir)
#         output_path.mkdir(exist_ok=True)
        
#         # Create filename
#         timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
#         safe_title = "".join(c for c in state["job_title"] if c.isalnum() or c in (' ', '-', '_')).strip()
#         safe_title = safe_title.replace(' ', '_')[:50]
#         model_short = state["model_name"].split('-')[0]
        
#         # Save resume
#         resume_filename = f"{timestamp}_{safe_title}_{model_short}.txt"
#         resume_path = output_path / resume_filename
        
#         with open(resume_path, 'w', encoding='utf-8') as f:
#             f.write(state["tailored_resume"])
        
#         # Save grading report
#         report_filename = f"{timestamp}_{safe_title}_{model_short}_REPORT.txt"
#         report_path = output_path / report_filename
        
#         with open(report_path, 'w', encoding='utf-8') as f:
#             f.write(f"RESUME TAILORING REPORT\n")
#             f.write(f"=" * 80 + "\n\n")
#             f.write(f"Job Title: {state['job_title']}\n")
#             f.write(f"Model Used: {state['model_name']}\n")
#             f.write(f"Date: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}\n")
#             f.write(f"Iterations: {state['iteration']}\n\n")
#             f.write(f"FINAL GRADE: {state['grade_score']}/100\n")
#             f.write(f"=" * 80 + "\n\n")
#             f.write(f"FEEDBACK:\n{state['grade_feedback']}\n\n")
#             f.write(f"=" * 80 + "\n")
#             f.write(f"Resume saved to: {resume_filename}\n")
        
#         return resume_path, report_path


# def main():
#     """Interactive CLI for the resume agent"""
#     print("\n" + "="*80)
#     print("🎯 LANGGRAPH RESUME TAILORING AGENT with GRADING")
#     print("="*80)
    
#     # Initialize agent
#     try:
#         agent = ResumeAgent()
#     except Exception as e:
#         print(f"\n❌ Error initializing agent: {e}")
#         print("\nMake sure you have set the appropriate API keys:")
#         print("  export ANTHROPIC_API_KEY='...'")
#         print("  export OPENAI_API_KEY='...'")
#         print("  export GOOGLE_API_KEY='...'")
#         return
    
#     # Display available models
#     print("\n📋 Available Models:")
#     print("\nAnthropic:")
#     for name in agent.supported_models["anthropic"].keys():
#         print(f"  - {name}")
#     print("\nOpenAI:")
#     for name in agent.supported_models["openai"].keys():
#         print(f"  - {name}")
#     print("\nGoogle:")
#     for name in agent.supported_models["gemini"].keys():
#         print(f"  - {name}")
    
#     # Get base resume
#     print("\n" + "-"*80)
#     print("\n📄 Load your base resume")
#     resume_path = input("Enter path to your resume file: ").strip()
    
#     try:
#         with open(resume_path, 'r', encoding='utf-8') as f:
#             original_resume = f.read()
#         print(f"✅ Resume loaded ({len(original_resume)} characters)")
#     except Exception as e:
#         print(f"❌ Error loading resume: {e}")
#         return
    
#     # Main loop
#     while True:
#         print("\n" + "="*80)
#         print("\n🎯 NEW JOB APPLICATION")
        
#         # Get job posting
#         print("\n1. Load job posting from file")
#         print("2. Paste job posting")
#         print("3. Quit")
        
#         choice = input("\nChoice (1/2/3): ").strip()
        
#         if choice == "3":
#             print("\n👋 Goodbye!")
#             break
        
#         job_posting = None
#         if choice == "1":
#             job_path = input("Enter path to job posting file: ").strip()
#             try:
#                 with open(job_path, 'r', encoding='utf-8') as f:
#                     job_posting = f.read()
#             except Exception as e:
#                 print(f"❌ Error: {e}")
#                 continue
#         elif choice == "2":
#             print("\nPaste job posting (Ctrl+D or Ctrl+Z when done):")
#             lines = []
#             try:
#                 while True:
#                     lines.append(input())
#             except EOFError:
#                 job_posting = "\n".join(lines)
#         else:
#             print("Invalid choice")
#             continue
        
#         if not job_posting:
#             print("No job posting provided")
#             continue
        
#         # Get job title
#         job_title = input("\nEnter job title (for filename): ").strip() or "Position"
        
#         # Select model
#         print("\n🤖 Select Model:")
#         print("1. claude-sonnet-4 (recommended)")
#         print("2. claude-opus-4")
#         print("3. gpt-4o")
#         print("4. gpt-4o-mini")
#         print("5. gemini-2.0-flash")
        
#         model_choice = input("\nChoice (1-5, or press Enter for default): ").strip()
        
#         model_map = {
#             "1": "claude-sonnet-4",
#             "2": "claude-opus-4",
#             "3": "gpt-4o",
#             "4": "gpt-4o-mini",
#             "5": "gemini-2.0-flash",
#             "": "claude-sonnet-4"
#         }
        
#         model_name = model_map.get(model_choice, "claude-sonnet-4")
        
#         # Set max iterations
#         max_iter = input("\nMax revision iterations (default 3): ").strip()
#         max_iterations = int(max_iter) if max_iter.isdigit() else 3
        
#         # Run the agent
#         print("\n" + "="*80)
#         print(f"🚀 Running agent with {model_name}")
#         print("="*80)
        
#         try:
#             final_state = agent.run(
#                 original_resume=original_resume,
#                 job_posting=job_posting,
#                 job_title=job_title,
#                 model_name=model_name,
#                 max_iterations=max_iterations
#             )
            
#             # Save results
#             resume_path, report_path = agent.save_result(final_state)
            
#             print("\n" + "="*80)
#             print("✅ SUCCESS!")
#             print("="*80)
#             print(f"\n📄 Tailored Resume: {resume_path}")
#             print(f"📊 Grading Report: {report_path}")
#             print(f"\n🎯 Final Score: {final_state['grade_score']}/100")
#             print(f"🔄 Iterations: {final_state['iteration']}")
            
#             # Show feedback summary
#             print(f"\n💬 Feedback Summary:")
#             feedback_lines = final_state['grade_feedback'].split('\n')[:3]
#             for line in feedback_lines:
#                 print(f"   {line}")
            
#             # Offer to view full report
#             view = input("\nView full grading report? (y/n): ").strip().lower()
#             if view == 'y':
#                 with open(report_path, 'r', encoding='utf-8') as f:
#                     print("\n" + f.read())
            
#         except Exception as e:
#             print(f"\n❌ Error running agent: {e}")
#             import traceback
#             traceback.print_exc()
        
#         # Continue?
#         cont = input("\n\nTailor resume for another job? (y/n): ").strip().lower()
#         if cont != 'y':
#             print("\n👋 Thanks for using the Resume Tailoring Agent!")
#             break


# if __name__ == "__main__":
#     main()