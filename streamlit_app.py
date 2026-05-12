import os
import streamlit as st
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI
from langchain.prompts import PromptTemplate
from langchain.chains import LLMChain
from langchain.chains.sequential import SequentialChain

load_dotenv()

st.set_page_config(page_title="Startup Idea Generator", layout="centered")
st.title("Startup Idea Generator")
st.write(
    "Enter an industry and a target audience, then generate a startup idea, name, tagline, and marketing pitch."
)

OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY")
if not OPENAI_API_KEY:
    st.error(
        "OPENAI_API_KEY is not set. Add it to your .env file or set the environment variable."
    )
    st.stop()

llm = ChatOpenAI(model="gpt-4o-mini", temperature=0.9)

industry = st.text_input("Industry", placeholder="e.g. healthcare, education, fintech")
audience = st.text_input("Target Audience", placeholder="e.g. small business owners, college students")

if st.button("Generate Startup"):
    if not industry.strip() or not audience.strip():
        st.warning("Please enter both an industry and a target audience.")
    else:
        with st.spinner("Generating your startup idea..."):
            idea_prompt = PromptTemplate(
                input_variables=["industry", "audience"],
                template="""
Generate a unique startup idea.

Industry: {industry}
Target Audience: {audience}

Startup Idea:
"""
            )

            name_prompt = PromptTemplate(
                input_variables=["startup_idea"],
                template="""
Create a catchy startup name for this idea:

{startup_idea}

Business Name:
"""
            )

            tagline_prompt = PromptTemplate(
                input_variables=["business_name"],
                template="""
Create a short catchy tagline for:

{business_name}

Tagline:
"""
            )

            pitch_prompt = PromptTemplate(
                input_variables=["startup_idea", "business_name", "tagline"],
                template="""
Create a short marketing pitch.

Startup Idea:
{startup_idea}

Business Name:
{business_name}

Tagline:
{tagline}

Marketing Pitch:
"""
            )

            idea_chain = LLMChain(llm=llm, prompt=idea_prompt, output_key="startup_idea")
            name_chain = LLMChain(llm=llm, prompt=name_prompt, output_key="business_name")
            tagline_chain = LLMChain(llm=llm, prompt=tagline_prompt, output_key="tagline")
            pitch_chain = LLMChain(llm=llm, prompt=pitch_prompt, output_key="marketing_pitch")

            final_chain = SequentialChain(
                chains=[idea_chain, name_chain, tagline_chain, pitch_chain],
                input_variables=["industry", "audience"],
                output_variables=[
                    "startup_idea",
                    "business_name",
                    "tagline",
                    "marketing_pitch",
                ],
                verbose=False,
            )

            result = final_chain({"industry": industry, "audience": audience})

        st.subheader("🚀 Startup Idea")
        st.write(result.get("startup_idea", ""))

        st.subheader("🏢 Business Name")
        st.write(result.get("business_name", ""))

        st.subheader("✨ Tagline")
        st.write(result.get("tagline", ""))

        st.subheader("📢 Marketing Pitch")
        st.write(result.get("marketing_pitch", ""))

st.markdown("---")
st.caption("Powered by Black box")
