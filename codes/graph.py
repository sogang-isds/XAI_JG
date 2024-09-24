from typing import TypedDict
from langchain.chat_models import ChatOpenAI
from langchain.utilities import GoogleSerperAPIWrapper
from langchain.agents import initialize_agent, Tool
from langchain.agents import AgentType
from langchain_core.prompts import PromptTemplate
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from langchain_core.output_parsers import StrOutputParser
from langchain.output_parsers import ResponseSchema, StructuredOutputParser
from langchain_core.output_parsers import JsonOutputParser
from langchain.agents import AgentExecutor, create_react_agent
from langgraph.graph import END, StateGraph
from langgraph.checkpoint.memory import MemorySaver
from langgraph.errors import GraphRecursionError
from langchain_core.runnables import RunnableConfig
import openai
import pandas as pd
import os

os.environ["LANGCHAIN_TRACING_V2"] = "true"
os.environ["LANGCHAIN_ENDPOINT"] = "https://api.smith.langchain.com"
os.environ["LANGCHAIN_PROJECT"] = "test"
os.environ["LANGCHAIN_API_KEY"] = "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"
os.environ["SERPER_API_KEY"] = "29dbf771429039d36b5e0194e8fe49b628688fb3"
os.environ["OPENAI_API_KEY"] = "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"

config = RunnableConfig(
    recursion_limit=5, configurable={"thread_id": "CORRECTIVE-SEARCH-RAG"}
)


class LangGraph:
    class GraphState(TypedDict):
        question: str  # 질문
        context: str  # 문서의 검색 결과
        answer: str
        relevance: str  # 답변의 문서에 대한 관련성
        row_index: int

    def __init__(self, df, max_recursion=3):
        self.df = df
        self.recursion_count = 0
        self.max_recursion = max_recursion
        self.agent_executor = self.create_agent_executor()
        self.workflow = self.create_workflow()

    def create_agent_executor(self):
        # 모델 설정
        model = ChatOpenAI(temperature=0.3, model='gpt-4o')
        
        # 검색 도구 설정
        search = GoogleSerperAPIWrapper()
        
        # def filtered_search(query):
        # results = search.results(query)
        # filtered_results = "\n".join(
        # [result['snippet'] for result in results['organic'][:3]])
        # return filtered_results

        tools = [
            Tool(
                name="Google Search",
                func=search.run,
                description="useful for when you need to ask with search",
                verbose=True
            )
        ]
        
        response_schemas = [
        ResponseSchema(name="관련 법령", description="사용자의 질문에 해당하는 법령의 '조항'(제*조의*)과 해당하는 '조항의 내용'만 그대로 가져와야 합니다." ),
        ]
        output_parser = StructuredOutputParser.from_response_schemas(response_schemas)
        format_instructions = output_parser.get_format_instructions()
        
        # 프롬프트 템플릿 설정
        template = '''Answer the following questions as best you can. You have access to the following tools:
        
        {tools} 
        
        Use the following format:
        
        Question: the input question you must answer in #Korean# and 임의로 특정 법 조항을 검색해서는 #절대# 안 된다. 
        Thought: you should find the relevant law
        Action: the action to take, should be one of {tool_names}
        Action Input: the input to the action
        Observation: the result of the action and 국가법령정보센터 또는 법무법인의 내용을 위주로 검토해야 한다.
        Thought: I now know the final answer and 법령과 조항의 내용을 반드시 그대로 가져와야 하며, 실제로 관련 법령이 없는 경우 반드시 #웹 검색 시 관련 조항 없음#으로 출력해야 된다.
        Final Answer: 반드시 *조의*(조항이름)과 조항의 내용의 형태로만 가져와 한국어로 대답해야 한다.
        
        Question: {input}
        Thought: {agent_scratchpad}'''
        
        prompt = PromptTemplate.from_template(template)
        
        # 에이전트 설정
        agent = create_react_agent(model, tools, prompt)
        agent_executor = AgentExecutor(
            agent=agent,
            tools=tools,
            verbose=True,
            partial_variables={"format_instructions": format_instructions},
            return_intermediate_step=True,
            handle_parsing_errors=True,
        )
        
        return agent_executor

    def create_workflow(self):
        workflow = StateGraph(LangGraph.GraphState)

        workflow.add_node("retrieve", self.retrieve_document)  
        workflow.add_node("relevance_check", self.relevance_check)  
        workflow.add_node("rewrite", self.rewrite)  
        workflow.add_node("search_on_web", self.search_on_web)  

        workflow.add_edge("retrieve", "search_on_web")  # 검색 -> 답변
        workflow.add_edge("search_on_web", "relevance_check")  # 재작성 -> 관련성 체크
        workflow.add_edge("rewrite", "search_on_web")

        workflow.add_conditional_edges(
            "relevance_check",  
            self.is_relevant,
            {
                "grounded": END,  
                "notGrounded": "rewrite",  
            },
        )

        workflow.set_entry_point("retrieve")
        return workflow

    def retrieve_document(self, state: GraphState, row_index=0) -> GraphState:
        state['question'] = None
        row = self.df.iloc[row_index]

        df_text = (
        f"입력 정관: {row['입력 정관']}\n"
        f"관련 법령: {row['관련 법령']}\n"
        f"관련 시행령: {row['관련 시행령']}\n"
    )
        state['context'] = df_text
        
        return LangGraph.GraphState(context=df_text)

    def rewrite(self, state: GraphState) -> GraphState:
        question = state["question"]
        context = state["context"]

        prompt = ChatPromptTemplate.from_messages(
            [
                (
                    "system",
                    "You a question re-writer that converts an input question to a better version to search a web."
                    "검색은 반드시 *한국어*로 해야 한다. 또한, #정관#의 키워드를 바탕으로 반드시 *변형*해서 질문을 생성해야 한다."
                    "정관에서 직접적으로 특정 법령을 언급하고 있는 경우 해당 법령을 검색해야한다."
                ),
                (
                    "human",
                    "Look at the initial question and based on the context's keyword, rewrite an improved question."
                    "\n\nHere is the initial question:\n ------- \n{question}\n ------- \n"
                    "\n\nHere is the initial context:\n ------- \n{context}\n ------- \n"
                    "\n\nFormulate an improved question in Korean:",
                ),
            ]
        )

        model = ChatOpenAI(temperature=0.3, model="gpt-4o")
        chain = prompt | model | StrOutputParser()
        response = chain.invoke({"question": question, "context": context})

        return LangGraph.GraphState(question=response)

    def search_on_web(self, state: GraphState) -> GraphState:
        question = state["question"]
        result = self.agent_executor.invoke({"input": question})
        output = result.get("output", "")
        
        return LangGraph.GraphState(answer=output)

    def relevance_check(self, state: GraphState) -> GraphState:
        print("relevance_check", state)
        # state['question'] = None
        row_index = 0
        row = self.df.iloc[row_index]

        df_text = (
            f"사용자 정관 조항: {row['입력 정관']}\n"
            # f"관련 법령: {row['법령']}\n"
            # f"관련 시행령: {row['시행령']}\n"
        )
        
        answer = state["answer"]
        
        prompt = PromptTemplate(
            template="""#사용자 정관 조항#
                        {data}
                        #추가 정보# 
                        {answer}
                        \n ------- \n
            "주어진 법령 정보가 #사용자 정관 조항#의 적법성을 판단하는데 사용되었는지 확인하고, 'notGrounded' 또는 'Grounded'로만 답하라."
            "주어진 법령이 업다면, 반드시 'notGrounded'로 답하라. "
            "관련 법령 정보가 주어진 경우 법령과 정관의 비교를 통해 관련성 여부를 판단하라."
            "\nIs the answer well-grounded in the context? Respond must with one of: 'grounded', or 'notGrounded'."
            """,
            input_variables=["answer", "df_text"],
        )
        
        model = ChatOpenAI(temperature=0.3, model="gpt-4o")
        chain = prompt | model | StrOutputParser()
        response = chain.invoke({"answer": answer, "data":df_text})
        
        return LangGraph.GraphState(relevance=response, answer=state['answer'])

    def is_relevant(self, state: GraphState) -> str:
        relevance = state.get('relevance')
        
        if relevance == 'grounded':
            return "grounded"
        elif relevance == 'notGrounded':
            return "notGrounded"

    def process_no_related(self):
        self.df['타 법령'] = ''
        memory = MemorySaver()
        app = self.workflow.compile(checkpointer=memory)
        
        index=0
        row = self.df.iloc[index]

    # 질문 생성
        question = f"'{row['조항 이름']}'과 관련 있는 법령 또는 법에 대해 알려줘. 한국어로 말해줘"

        # GraphState 입력 생성
        inputs = LangGraph.GraphState(question=question, row_index=index, context=None, answer=None, relevance=None)

        try:
            output_state = None 
            for output in app.stream(inputs, config=config):
                output_state = output  

            if output_state:
                answer_result = output_state.get("relevance_check", {}).get("answer", "")

                # 결과를 데이터프레임에 저장
                self.df.at[index, '타 법령'] = answer_result

        except GraphRecursionError as e:
            print(f"Recursion limit reached: {e}")

    # 선택한 행의 결과 반환
        return self.df.iloc[index].rename({'관련 법령':'관련 상법', '관련 시행령':'관련 상법시행령'})