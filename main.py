import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import statsmodels.api as sm

data = pd.read_csv('D:/Giova/Documentos/1-cefet/10_2023.2/gestao_do_conhecimento_da_informacao/trabs/trab02-dataset/dataset/dataset_analise/tmdb5000_movies-ALT.csv', low_memory=False)

data = data[data['ORCAMENTO'] >= 0]

data['ID'] = pd.to_numeric(data['ID'], errors='coerce')
data['TITULO'] = data['TITULO'].astype(str)
data['GENEROS'] = data['GENEROS'].apply(eval)
data['DATA_LANCAMENTO'] = pd.to_datetime(data['DATA_LANCAMENTO'], errors='coerce')
data['DURACAO'] = pd.to_numeric(data['DURACAO'], errors='coerce')
data['ORCAMENTO'] = pd.to_numeric(data['ORCAMENTO'], errors='coerce')
data['RECEITA'] = pd.to_numeric(data['RECEITA'], errors='coerce')
data['MEDIA_VOTOS'] = pd.to_numeric(data['MEDIA_VOTOS'], errors='coerce')
data['QTD_VOTOS'] = pd.to_numeric(data['QTD_VOTOS'], errors='coerce')

############################ DETERMINAR GÊNERO DOMINANTE:

def determinar_genero_dominante(generos):
    for genre in generos:
        if genre['name'] == 'Animation':
            return 'Animação'
    for genre in generos:
        if genre['name'] == 'Science Fiction':
            return 'Ficção Científica'
    for genre in generos:
        if genre['name'] == 'Horror':
            return 'Terror'
    for genre in generos:
        if genre['name'] == 'War':
            return 'Guerra'
    for genre in generos:
        if genre['name'] == 'Fantasy':
            return 'Fantasia'
    for genre in generos:
        if genre['name'] == 'Action':
            return 'Ação'
    for genre in generos:
        if genre['name'] == 'Adventure':
            return 'Aventura'
    for genre in generos:
        if genre['name'] == 'Mystery':
            return 'Mistério'
    for genre in generos:
        if genre['name'] == 'Thriller':
            return 'Thriller'
    for genre in generos:
        if genre['name'] == 'Crime':
            return 'Crime'
    for genre in generos:
        if genre['name'] == 'Comedy':
            return 'Comédia'
    for genre in generos:
        if genre['name'] == 'Romance':
            return 'Romance'
    for genre in generos:
        if genre['name'] == 'Drama':
            return 'Drama'
    return None

data['GENERO_DOMINANTE'] = data['GENEROS'].apply(determinar_genero_dominante)

############################ DETERMINAR FAIXAS DE ORÇAMENTO:

budget_bins = [100000, 500000, 1000000, 5000000, 10000000, 20000000, 40000000, 80000000, 120000000, 160000000, 200000000, 240000000, 300000000]
budget_labels = ['0.1 - 0.5', '0.5 - 1', '1 - 5', '5 - 10',
                 '10 - 20', '20 - 40', '40 - 80', '80 - 120', '120 - 160 ',
                 '160 - 200', '200 - 240', '240 - 300']
data['ORCAMENTO_FAIXA'] = pd.cut(data['ORCAMENTO'], bins=budget_bins, labels=budget_labels, include_lowest=True)

############################ ANÁLISE BÁSICA DAS VARIÁVEIS: 

genero_dominante_mode = data['GENERO_DOMINANTE'].mode().iloc[0]
genero_dominante_frequencia = data['GENERO_DOMINANTE'].value_counts()

media_orcamento = data['ORCAMENTO'].mean()
mediana_orcamento = data['ORCAMENTO'].median()
desvio_padrao_orcamento = data['ORCAMENTO'].std()

media_receita = data['RECEITA'].mean()
mediana_receita = data['RECEITA'].median()
desvio_padrao_receita = data['RECEITA'].std()

media_avaliacoes = data['MEDIA_VOTOS'].mean()
desvio_padrao_avaliacoes = data['MEDIA_VOTOS'].std()

media_QTD_VOTOS = data['QTD_VOTOS'].mean()
desvio_padrao_QTD_VOTOS = data['QTD_VOTOS'].std()

print(f'1. Gênero Dominante: Moda - {genero_dominante_mode}\n Frequência:\n{genero_dominante_frequencia}')
print(f'2. Orçamento: Média - {media_orcamento}, Mediana - {mediana_orcamento}, Desvio Padrão - {desvio_padrao_orcamento}')
print(f'   Receita: Média - {media_receita}, Mediana - {mediana_receita}, Desvio Padrão - {desvio_padrao_receita}')
print(f'3. Avaliações (Média de Votos): Média - {media_avaliacoes}, Desvio Padrão - {desvio_padrao_avaliacoes}')
print(f'4. QTD_VOTOS: Média - {media_QTD_VOTOS}, Desvio Padrão - {desvio_padrao_QTD_VOTOS}')

############################ GRÁFICO E MÉTODOS ESTATÍSTICOS (ORÇAMENTO E MÉDIA DE AVALIAÇÃO): 

plt.figure(figsize=(14, 8))
sns.barplot(x='ORCAMENTO_FAIXA', y='MEDIA_VOTOS', data=data, ci=None)
plt.title('Média de avaliação por Faixa de Orçamento')
plt.xlabel('FAIXA DE ORÇAMENTO (EM MILHÕES DE US$)')
plt.ylabel('MÉDIA DE AVALIAÇÃO')
plt.show()

data = data[data['ORCAMENTO'] >= 0]
data_regressao = data[['ORCAMENTO', 'MEDIA_VOTOS']].dropna()
X = sm.add_constant(data_regressao['ORCAMENTO'])
model = sm.OLS(data_regressao['MEDIA_VOTOS'], X)
results = model.fit()
print(results.summary())

############################ GRÁFICO E MÉTODOS ESTATÍSTICOS (ORÇAMENTO E POPULARIDADE):

plt.figure(figsize=(14, 8))
sns.barplot(x='ORCAMENTO_FAIXA', y='QTD_VOTOS', data=data, ci=None)
plt.title('Relação entre Orçamento e Popularidade')
plt.xlabel('FAIXA DE ORÇAMENTO (EM MILHÕES DE US$)')
plt.ylabel('POPULARIDADE MÉDIA (QUANTIDADE DE AVALIAÇÕES)')
plt.show()

X = sm.add_constant(data['ORCAMENTO'])
y = data['QTD_VOTOS']
model = sm.OLS(y, X).fit()
print(model.summary())

############################ GRÁFICO (GÊNERO DOMINANTE E MÉDIA DE AVALIAÇÃO):

plt.figure(figsize=(14, 8))
sns.barplot(x='GENERO_DOMINANTE', y='MEDIA_VOTOS', data=data, ci=None, order=data.groupby('GENERO_DOMINANTE')['MEDIA_VOTOS'].mean().sort_values().index)
plt.title('Média de avaliação por Gênero Dominante')
plt.xlabel('GÊNERO DOMINANTE')
plt.ylabel('MÉDIA DE AVALIAÇÃO')
plt.show()

############################ GRÁFICO (GÊNERO DOMINANTE E ORÇAMENTO):

plt.figure(figsize=(14, 8))
data_sorted = data.groupby('GENERO_DOMINANTE')['ORCAMENTO'].mean().sort_values().index
ax = sns.barplot(x='GENERO_DOMINANTE', y='ORCAMENTO', data=data, ci=None, order=data_sorted)
for p in ax.patches:
    ax.annotate(f'${p.get_height():,.0f}', (p.get_x() + p.get_width() / 2., p.get_height()), ha='center', va='baseline')
plt.title('Relação entre Gênero Dominante e Orçamento')
plt.xlabel('GÊNERO DOMINANTE')
plt.ylabel('ORÇAMENTO MÉDIO (EM US$)')
plt.show()

############################ GRÁFICO (ORÇAMENTO E RECEITA):

def grafico_variacao_orcamento_receita(data, top_n_filmes):
    filmes_sucesso = data.nlargest(top_n_filmes, 'RECEITA')
    plt.figure(figsize=(16.8, 9.6))
    plt.barh(filmes_sucesso.index, filmes_sucesso['ORCAMENTO'], color='orange', label='Orçamento')
    plt.barh(filmes_sucesso.index, filmes_sucesso['RECEITA'], color='blue', label='Receita', left=filmes_sucesso['ORCAMENTO'])
    plt.title(f'Variação de Orçamento e Receita para os Top {top_n_filmes} Filmes de Maior Receita')
    plt.xlabel('VALOR (EM US$)')
    plt.ylabel('FILMES')
    plt.legend()
    plt.show()

grafico_variacao_orcamento_receita(data, top_n_filmes=200)