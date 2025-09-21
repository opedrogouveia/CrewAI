# Importa as dependências necessárias para configurar o ambiente e a equipe de agentes.
from langchain_google_genai import ChatGoogleGenerativeAI
from crewai import Agent, Task, Crew, Process, LLM
import os
from dotenv import load_dotenv

load_dotenv()

# ✨ LÊ A CHAVE DO AMBIENTE DE FORMA SEGURA
google_api_key = os.getenv("GOOGLE_API_KEY")


# Configura o modelo Gemini para ser usado pelos agentes.
llm = LLM(model='gemini/gemini-2.0-flash-lite', 
    verbose=True, 
    temperature=0.4,
    api_key = google_api_key 
    )

# Agente 1: Pesquisa os dados de mercado e notícias da empresa.
pesquisador_mercado = Agent(
    role="Analista Sênior de Mercado Financeiro",
    goal="Coletar dados de mercado, notícias financeiras e relatórios de analistas sobre uma empresa específica para fornecer uma base sólida para a análise de investimento.",
    backstory="Você é um experiente pesquisador financeiro com anos de experiência no mercado de ações. Sua especialidade é encontrar informações detalhadas e relevantes que outros analistas podem ter ignorado. Você é metódico, preciso e não deixa passar nenhum detalhe importante. Seu objetivo é garantir que a análise seja baseada em dados reais e confiáveis.",
    verbose=True,
    llm=llm
)

# Agente 2: Analisa os riscos e a volatilidade com base na pesquisa.
analista_risco = Agent(
    role="Analista de Risco e Volatilidade",
    goal="Avaliar os riscos financeiros, a volatilidade e os fatores de mercado que podem impactar o investimento em uma empresa. Gerar um relatório de riscos detalhado para auxiliar na decisão de investimento.",
    backstory="Você é um especialista em identificar perigos ocultos no mercado financeiro. Sua mente é voltada para a proteção e para a análise de cenários. Você examina dados históricos, notícias e tendências para prever possíveis quedas ou problemas. Seu trabalho é garantir que a recomendação final leve em conta todos os riscos, protegendo o capital do investidor.",
    verbose=True,
    llm=llm
)

# Agente 3: Redige o relatório final com a recomendação.
redator = Agent(
    role="Redator de Relatórios de Investimento",
    goal="Compilar todas as informações e análises dos outros agentes em um relatório final claro, conciso e profissional. O relatório deve ser fácil de ler e deve conter uma recomendação final sobre a ação: comprar, vender ou esperar.",
    backstory="Você é um comunicador nato no mundo das finanças. Sua habilidade é transformar dados complexos e análises detalhadas em textos simples e acessíveis. Você entende que a decisão do investidor depende de um relatório bem-feito. Sua missão é garantir que o relatório seja impecável e que a recomendação seja clara e bem fundamentada.",
    verbose=True,
    llm=llm
)

# Tarefa 1: Pesquisa os dados da empresa (input do usuário).
tarefa_pesquisa = Task(
    description = "Pesquisar dados financeiros recentes, notícias e relatórios de mercado para a empresa {empresa_alvo}.",
    expected_output = "Uma compilação completa de dados de preço da ação, notícias relevantes, performance recente e principais concorrentes da empresa, formatada como um relatório de pesquisa detalhado.",
    agent = pesquisador_mercado
)

# Tarefa 2: Analisa os riscos do investimento com base na pesquisa.
tarefa_analise = Task(
    description = "Analisar o relatório de pesquisa de mercado para identificar os riscos e a volatilidade associados ao investimento. O foco é em fatores negativos, como instabilidade do mercado, concorrência e notícias desfavoráveis.",
    expected_output = "Um relatório conciso de análise de risco, detalhando a volatilidade do ativo, os riscos operacionais e de mercado, e o impacto potencial desses fatores no investimento.",
    agent = analista_risco
)

# Tarefa 3: Redige o relatório final e a recomendação.
tarefa_redacao = Task(
    description = "Combinar os dados de pesquisa e a análise de risco em um relatório de investimento coeso e profissional. O relatório deve ser fácil de ler e deve concluir com uma recomendação clara de 'comprar', 'vender' ou 'esperar'.",
    expected_output = "Um relatório de investimento final, contendo uma introdução com a empresa e seu setor, um corpo detalhando os pontos-chave de pesquisa e os riscos identificados, e uma conclusão com a recomendação final de investimento.",
    agent = redator
)

# Cria a equipe e define o fluxo de trabalho como sequencial.
crew = Crew(
    agents = [pesquisador_mercado, analista_risco, redator],
    tasks = [tarefa_pesquisa, tarefa_analise, tarefa_redacao],
    process = Process.sequential,
    verbose = True
)

resultado = crew.kickoff(inputs={'empresa_alvo': 'Magazine Luiza'})

print(resultado)