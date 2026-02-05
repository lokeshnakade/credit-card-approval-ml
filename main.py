from src.data_preprocessing import preprocess_data
from src.model_training import train_models
from src.evaluation import evaluate_models




def main():
df = preprocess_data()
results = train_models(df)
evaluate_models(results)




if __name__ == '__main__':
main()