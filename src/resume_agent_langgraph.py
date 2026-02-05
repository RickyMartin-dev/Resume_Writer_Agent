#!/usr/bin/env python3
"""
LangGraph Resume Tailoring Agent with Grading
Multi-model support (Anthropic, OpenAI, Gemini) with chat history
"""

import os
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
                "gpt-4o": "gpt-4o",
                "gpt-4o-mini": "gpt-4o-mini",
                "gpt-4-turbo": "gpt-4-turbo"
            },
            "gemini": {
                "gemini-2.0-flash": "gemini-2.0-flash-exp",
                "gemini-1.5-pro": "gemini-1.5-pro",
                "gemini-1.5-flash": "gemini-1.5-flash"
            }
        }
        
        # Build the graph
        self.graph = self._build_graph()
        
    def _get_llm(self, model_name: str):
        """Get the appropriate LLM based on model name"""
        if model_name.startswith("claude"):
            api_key = os.environ.get("ANTHROPIC_API_KEY")
            if not api_key:
                raise ValueError("ANTHROPIC_API_KEY not set")
            model_id = self.supported_models["anthropic"].get(model_name)
            return ChatAnthropic(model=model_id, api_key=api_key, temperature=0)
            
        elif model_name.startswith("gpt"):
            api_key = os.environ.get("OPENAI_API_KEY")
            if not api_key:
                raise ValueError("OPENAI_API_KEY not set")
            model_id = self.supported_models["openai"].get(model_name)
            return ChatOpenAI(model=model_id, api_key=api_key, temperature=0)
            
        elif model_name.startswith("gemini"):
            api_key = os.environ.get("GOOGLE_API_KEY")
            if not api_key:
                raise ValueError("GOOGLE_API_KEY not set")
            model_id = self.supported_models["gemini"].get(model_name)
            return ChatGoogleGenerativeAI(model=model_id, google_api_key=api_key, temperature=0)
        
        else:
            raise ValueError(f"Unsupported model: {model_name}")
    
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
        """Node: Tailor the resume to the job posting"""
        print(f"\n🤖 [{state['model_name']}] Tailoring resume... (Iteration {state.get('iteration', 1)})")
        
        llm = self._get_llm(state["model_name"])
        
        # Build the prompt
        if state.get("iteration", 1) == 1:
            system_prompt = """You are an expert resume writer and career coach. Your task is to tailor a resume to a specific job posting.

Analyze the key requirements, skills, and keywords in the job posting, then optimize the resume by:
1. Reordering and emphasizing relevant experience and skills
2. Adjusting the summary/objective to align with the role
3. Highlighting accomplishments that match the job requirements
4. Incorporating relevant keywords naturally throughout
5. Maintaining honesty - never fabricate experience or skills

Keep the same general format and structure, but optimize content for this specific role. Make it ATS-friendly with relevant keywords.

Return ONLY the tailored resume content, no preamble or explanation."""
            
            user_prompt = f"""<original_resume>
{state['original_resume']}
</original_resume>

<job_posting>
{state['job_posting']}
</job_posting>

Tailor this resume for the job posting."""
        
        else:
            # Revision based on feedback
            system_prompt = """You are an expert resume writer. Revise the resume based on the feedback provided to better match the job posting."""
            
            user_prompt = f"""<original_resume>
{state['original_resume']}
</original_resume>

<current_tailored_resume>
{state['tailored_resume']}
</current_tailored_resume>

<job_posting>
{state['job_posting']}
</job_posting>

<feedback>
Score: {state['grade_score']}/100
{state['grade_feedback']}
</feedback>

Revise the tailored resume to address the feedback and improve the score."""
        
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
            "iteration": state.get("iteration", 0) + 1
        }
    
    def grade_resume_node(self, state: AgentState) -> dict:
        """Node: Grade the tailored resume against the job posting"""
        print(f"\n📊 [{state['model_name']}] Grading tailored resume...")
        
        llm = self._get_llm(state["model_name"])
        
        system_prompt = """You are an expert ATS (Applicant Tracking System) and hiring manager evaluator. 

Grade the tailored resume against the job posting on a scale of 0-100 based on:
1. Keyword match (25 points) - Presence of key terms from job posting
2. Relevant experience (25 points) - How well experience aligns with requirements
3. Skills alignment (20 points) - Match between candidate skills and job needs
4. ATS optimization (15 points) - Format, keywords, readability
5. Impact and achievements (15 points) - Quantified results and accomplishments

Return your response in this EXACT format:
SCORE: [number 0-100]
FEEDBACK: [detailed feedback on strengths and areas for improvement]"""
        
        user_prompt = f"""<job_posting>
{state['job_posting']}
</job_posting>

<tailored_resume>
{state['tailored_resume']}
</tailored_resume>

Grade this tailored resume against the job posting."""
        
        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_prompt)
        ]
        
        response = llm.invoke(messages)
        grade_text = response.content
        
        # Parse the score and feedback
        try:
            score_line = [line for line in grade_text.split('\n') if line.startswith('SCORE:')][0]
            score = int(score_line.split(':')[1].strip())
            
            feedback_start = grade_text.find('FEEDBACK:')
            feedback = grade_text[feedback_start + 9:].strip()
        except:
            score = 70  # Default if parsing fails
            feedback = grade_text
        
        print(f"   Score: {score}/100")
        
        # Add to chat history
        new_messages = [
            HumanMessage(content="Grade the tailored resume"),
            AIMessage(content=f"Score: {score}/100\n{feedback[:200]}...")
        ]
        
        return {
            "grade_score": score,
            "grade_feedback": feedback,
            "messages": new_messages
        }
    
    def revise_resume_node(self, state: AgentState) -> dict:
        """Node: Revise resume based on feedback"""
        print(f"\n🔄 [{state['model_name']}] Revising resume based on feedback...")
        
        # This node delegates back to tailor_resume_node via iteration
        return {}
    
    def should_revise_decision(self, state: AgentState) -> Literal["revise", "end"]:
        """Decision: Should we revise the resume or end?"""
        score = state["grade_score"]
        iteration = state.get("iteration", 1)
        max_iterations = state.get("max_iterations", 3)
        
        # End if score is good enough or max iterations reached
        if score >= 85 or iteration >= max_iterations:
            print(f"\n✅ Final score: {score}/100 (Iterations: {iteration})")
            return "end"
        else:
            print(f"\n🔄 Score {score}/100 is below 85. Revising... (Iteration {iteration}/{max_iterations})")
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
            "should_revise": True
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
            f.write(f"Iterations: {state['iteration']}\n\n")
            f.write(f"FINAL GRADE: {state['grade_score']}/100\n")
            f.write(f"=" * 80 + "\n\n")
            f.write(f"FEEDBACK:\n{state['grade_feedback']}\n\n")
            f.write(f"=" * 80 + "\n")
            f.write(f"Resume saved to: {resume_filename}\n")
        
        return resume_path, report_path


def main():
    """Interactive CLI for the resume agent"""
    print("\n" + "="*80)
    print("🎯 LANGGRAPH RESUME TAILORING AGENT with GRADING")
    print("="*80)
    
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
    print("\n" + "-"*80)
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
        print("\n" + "="*80)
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
        print("5. gemini-2.0-flash")
        
        model_choice = input("\nChoice (1-5, or press Enter for default): ").strip()
        
        model_map = {
            "1": "claude-sonnet-4",
            "2": "claude-opus-4",
            "3": "gpt-4o",
            "4": "gpt-4o-mini",
            "5": "gemini-2.0-flash",
            "": "claude-sonnet-4"
        }
        
        model_name = model_map.get(model_choice, "claude-sonnet-4")
        
        # Set max iterations
        max_iter = input("\nMax revision iterations (default 3): ").strip()
        max_iterations = int(max_iter) if max_iter.isdigit() else 3
        
        # Run the agent
        print("\n" + "="*80)
        print(f"🚀 Running agent with {model_name}")
        print("="*80)
        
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
            
            print("\n" + "="*80)
            print("✅ SUCCESS!")
            print("="*80)
            print(f"\n📄 Tailored Resume: {resume_path}")
            print(f"📊 Grading Report: {report_path}")
            print(f"\n🎯 Final Score: {final_state['grade_score']}/100")
            print(f"🔄 Iterations: {final_state['iteration']}")
            
            # Show feedback summary
            print(f"\n💬 Feedback Summary:")
            feedback_lines = final_state['grade_feedback'].split('\n')[:3]
            for line in feedback_lines:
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