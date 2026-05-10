import logging
import textwrap
from typing import List, Dict, Any

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[logging.StreamHandler()]
)
logger = logging.getLogger(__name__)

class ResponseGenerator:
    """
    A professional response generator for a RAG pipeline that enforces strict
    grounding to prevent hallucinations using a local instruction-tuned model.
    """
    
    def __init__(self, model_name: str = "google/flan-t5-base"):
        self.model_name = model_name
        self.tokenizer = None
        self.model = None
        
        self.load_generation_model()

    def load_generation_model(self):
        """Loads the tokenizer and model into memory."""
        try:
            from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
        except ImportError:
            logger.error("transformers is not installed. Run `pip install transformers torch sentencepiece`")
            raise
            
        logger.info(f"Loading generation model '{self.model_name}'...")
        # Load tokenizer and model. Using cpu for stable local execution.
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        self.model = AutoModelForSeq2SeqLM.from_pretrained(self.model_name)
        logger.info("Generation model loaded successfully.")

    def build_prompt(self, query: str, retrieved_chunks: List[Dict[str, Any]]) -> str:
        """
        Constructs a strict anti-hallucination prompt combining the query and context.
        """
        # 1. Aggregate context
        context_texts = []
        for chunk in retrieved_chunks:
            # We add a generic bullet point to structure the context cleanly
            context_texts.append(f"- {chunk.get('content', '')}")
            
        aggregated_context = "\n".join(context_texts)
        
        # 2. Build the strict prompt
        prompt = textwrap.dedent(f"""\
            Answer the question based only on the context below. If the answer is not in the context, output exactly "I cannot answer this based on the context".
            
            Context: {aggregated_context}
            
            Question: {query}
            
            Answer: """)
            
        return prompt

    def generate_response(self, query: str, retrieved_chunks: List[Dict[str, Any]]) -> str:
        """
        Generates a grounded response using the loaded model.
        """
        if not query or not query.strip():
            logger.warning("Empty query provided to generator.")
            return "Please provide a valid question."
            
        if not retrieved_chunks:
            logger.warning("No context provided. Executing strict fallback.")
            return "Sorry, I could not find that information in the institutional knowledge base."
            
        prompt = self.build_prompt(query, retrieved_chunks)
        
        # Tokenize prompt
        inputs = self.tokenizer(prompt, return_tensors="pt", max_length=1024, truncation=True)
        
        # Generate with strict deterministic settings to prevent hallucination
        logger.info("Generating response...")
        outputs = self.model.generate(
            **inputs,
            max_new_tokens=150,
            do_sample=False,       # Deterministic greedy decoding
            temperature=0.0,       # Zero temperature for factual consistency (transformers might warn if do_sample=False, so just let default greedy apply or pass nothing, but setting it explicitly is fine for FLAN)
            repetition_penalty=1.1 # slight penalty to avoid loops
        )
        
        raw_response = self.tokenizer.decode(outputs[0], skip_special_tokens=True)
        return raw_response

    def format_response(self, raw_response: str, retrieved_chunks: List[Dict[str, Any]]) -> str:
        """
        Cleans the response and appends source attribution.
        """
        # If the model fell back to the exact failure string, don't append sources
        failure_trigger = "i cannot answer this based on the context"
        if failure_trigger in raw_response.lower() or "sorry" in raw_response.lower():
            return "Sorry, I could not find that information in the institutional knowledge base."
            
        # Extract unique sources
        sources = {}
        for chunk in retrieved_chunks:
            dept = chunk.get('department')
            url = chunk.get('source_url')
            if dept and url:
                sources[dept] = url
                
        # Build attribution footer
        attribution_lines = ["\n", "-" * 40, "Sources:"]
        for dept, url in sources.items():
            attribution_lines.append(f"• {dept}: {url}")
            
        formatted_response = raw_response + "\n".join(attribution_lines)
        return formatted_response


def main():
    logger.info("Initializing Response Generator...")
    try:
        generator = ResponseGenerator()
    except Exception as e:
        logger.error(f"Initialization failed: {e}")
        return

    # Mock Data for testing
    test_query_1 = "What is the mission of the IT department?"
    mock_chunks_1 = [
        {
            "department": "Information Technology",
            "section": "Mission",
            "content": "1. Imparting knowledge through innovative methodologies to meet the growing challenges of industry. 2. Providing a framework for professional career to function in multi-disciplinary teams, higher education and research activities. 3. Empowering the students to be socially responsible through life-long learning.",
            "source_url": "https://www.psnacet.edu.in/B-Tech-IT/About.php"
        }
    ]
    
    test_query_2 = "What year was the college founded?"
    # The answer to this is NOT in the mock chunk below
    mock_chunks_2 = mock_chunks_1
    
    print("\n" + "="*50)
    print("TEST 1: Valid Answer Extraction")
    print("="*50)
    print(f"QUERY: {test_query_1}")
    raw_answer_1 = generator.generate_response(test_query_1, mock_chunks_1)
    final_answer_1 = generator.format_response(raw_answer_1, mock_chunks_1)
    print(f"\nPROMPT PREVIEW:\n{generator.build_prompt(test_query_1, mock_chunks_1)}")
    print(f"\nFINAL OUTPUT:\n{final_answer_1}")
    
    print("\n" + "="*50)
    print("TEST 2: Anti-Hallucination Fallback")
    print("="*50)
    print(f"QUERY: {test_query_2}")
    raw_answer_2 = generator.generate_response(test_query_2, mock_chunks_2)
    final_answer_2 = generator.format_response(raw_answer_2, mock_chunks_2)
    print(f"\nFINAL OUTPUT:\n{final_answer_2}")
    print("="*50)

if __name__ == "__main__":
    main()
