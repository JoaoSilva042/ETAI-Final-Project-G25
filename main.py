import yaml
import pandas as pd
import warnings

from src.data import load_data
from datetime import datetime
from sklearn.exceptions import ConvergenceWarning

from src.cleaning import clean_dataset
from src.feature_engineering import feature_engineering
from src.split import split_dev_holdout, split_XY
from src.train import train_task, choose_threshold
from src.artifacts import update_metadata, save_task_model
from src.results import save_scores


warnings.filterwarnings("ignore", category=ConvergenceWarning)


def load_config(path: str = "config.yaml") -> dict:
    with open(path, encoding="utf-8") as file:
        return yaml.safe_load(file)

def main():

    #load do config função load_config(path): -> config dict

    config = load_config()

    #load data config[data]: -> dataset - config com data
    
    df = load_data(config["data"]["train"])

    print(df.shape)

    #transforamar missing_values/placeholder_missing em Nan - config com placeholder tokens
    #limpar erros de valores impossiveis para nan(data): -> data - config com regras para colunas
    #fazer os mappings de valores com erros em categorias(data): -> data - config com mappings
    #tirar variáveis a mais(data): -> data - config com collumns_to_drop
    #limpar duplicados  data_duplicates(data): -> data -  config com id - limpamos agora porque duas linhas em que os valores missing têm placeholders diferentes, depois da limpeza ficam iguais
    seed = config["project"]["seed"]
    cleaning_config = config["cleaning"]
    df_clean = clean_dataset(df, cleaning_config, is_train = True)

    print(df_clean.shape)
    #fazer feature engineering(data) -> data - config com features a fazer + categorical e numerical - ver como fazemos isto, só podemos fazer aqui features que não aprendam com os dados
    engineering_config = config["feature_engineering"]
    df_eng = feature_engineering(df_clean, engineering_config )
    print(df_eng.shape)

    #separar o X de y(data): -> X, Y_reg, Y_clas extra se houver - config com target
    dev, holdout = split_dev_holdout(df_eng, config["validation"])
    dev = dev.reset_index(drop = True)
    holdout = holdout.reset_index(drop = True)
    X_dev,y_reg_dev, y_class_dev,  extras_dev = split_XY(dev, config["columns"])
    X_hd, y_reg_hd, y_class_hd, extras_hd = split_XY(holdout, config["columns"])

    print("dev:", X_dev.shape, "| holdout:", X_hd.shape)
    #trancar o test temporal(X,Y, datas do teste) -> X_dev, Y_dev, X_test, Y_test - config com datas do teste final 
    #Pipelines para o modelo classificação e para o modelo regressão com preprocessing(feature engineering + imputing), feature selection e modelo
    reg_mask = (y_class_dev == 1) & (y_reg_dev.notna())
    print("linhas de regressão:", reg_mask.sum() )

    date_col = extras_dev[config["columns"]["extras"]["date"]]

    results = {}
    results["classification"] = train_task(X_dev, y_class_dev, date_col, config, "classification", seed)
    results["regression"] = train_task(X_dev[reg_mask], y_reg_dev[reg_mask], date_col[reg_mask], config, "regression", seed)
    
    for task, res in results.items():
        print(f"\n--- {task} ---")
        print(pd.DataFrame(res["fold_metrics"]))
        print("fold_scores:", res["fold_scores"])

    #escolher o threshold para o F1
    oof = results["classification"]["oof"]
    threshold, best_f1 = choose_threshold(oof["y_true"], oof["y_pred"])
    print(f"threshold = {threshold:.2f} | F1 = {best_f1:.3f}")

    #guardar os modelos 
    for task, res in results.items():
        save_task_model(res["final_model"], task, config, "dev")

    update_metadata(config, "dev", classification_threshold=threshold, expected_model_input_columns= list(X_dev.columns) )

    #guardar os outputs de cada corrida num csv para comparações
    run = datetime.now().strftime("%Y-%m-%d %H:%M")      # uma vez, para as duas linhas
    rows = []

    for task, res in results.items():
        task_cfg = config["tasks"][task]
        prep, anomaly, sel, model_cfg = (task_cfg["preprocessing"], task_cfg["anomaly"],
                                         task_cfg["feature_selection"], task_cfg["model"])
        means = pd.DataFrame(res["fold_metrics"]).mean()
        floor = pd.DataFrame(res["floor_metrics"]).mean()
        

        row = {
            "run": run,
            "task": task,
            "model": model_cfg["type"],
            "log_target": model_cfg.get("log_target", False) if task == "regression" else "",
            "imputer": prep["numeric_imputer"]["name"],
            "imputer_params": str(prep["numeric_imputer"].get("params", {})),
            "scaler": prep["scaler"],
            "categorical_scaler": prep.get("categorical_scaler", ""),
            "encoder": prep["encoder"],
            "feature_selection": sel["method"] if sel["enabled"] else "none",
            "anomaly": anomaly["method"] if anomaly["enabled"] else "none",
            "tuned": task_cfg["tune"],
            "n_trials": config["tuning"]["n_trials"] if task_cfg["tune"] else 0,
            "metric": task_cfg["metric"],
        }

        # os folds da métrica principal (para o teste estatístico entre corridas)
        for i, score in enumerate(res["fold_scores"]):
            row[f"fold_{i + 1}"] = score

        # a média de cada métrica: do modelo, e do floor (dummy) ao lado
        for name, value in means.items():
            row[name] = value
        for name, value in floor.items():
            row[f"floor_{name}"] = value

        rows.append(row)

    save_scores(config["outputs"]["scoreboard"], rows)
    print(f"Scoreboard: {len(rows)} linhas acrescentadas a {config['outputs']['scoreboard']}")



    # depois voltamos a treinar o modelo no dev completo e testamos na parte que demos holdout

    # aqui o config vai ter que ter os search spaces para cada modelo, os métodos de imputation para cada tipo de variavel, os scalers, o modelo ativo para classificação e o de regressão 
    #, tem que ter alguma menção de onde começam e acabam os folds, seja os inner como os outer, a selection metric e as outras metricas

    # no final guardamos os melhores modelos - o config tem que ter o path para guardar os modelos 





    #notas:
      #Para cada pipline:
       # """para cada outer fold (3):
            #outer_train, outer_val = ...
            #Optuna: para cada trial
                #testa uns hiperparâmetros
                #score do trial = média nos 3 inner folds (que estão DENTRO do outer_train)
            #melhores hiperparâmetros → treina no outer_train completo
            #avalia no outer_val → 1 score
        #média dos 3 scores do outer = estimativa honesta"""

    #def train_task(X, y, config, task):
    # 0. ler a parte da config desta tarefa
    #    task_cfg = config[task]   -> modelo, search space, métricas, selection_metric

    # 1. construir a pipeline (por treinar)
    #    build_pipeline(config, task) -> Pipeline(preprocessing -> selection -> modelo)

    # 2. criar os splitters
    #    outer_cv = TimeSeriesSplit(n_splits = config[...]["outer_splits"])
    #    inner_cv = TimeSeriesSplit(n_splits = config[...]["inner_splits"])

    # 3. NESTED CV — estimativa honesta
    #    para cada (train_idx, val_idx) em outer_cv.split(X):
    #        X_tr, y_tr = X[train_idx], y[train_idx]
    #        X_val, y_val = X[val_idx], y[val_idx]
    #
    #        best_params = tune(pipeline, X_tr, y_tr, inner_cv, search_space, n_trials)
    #        modelo = pipeline com best_params, treinado em X_tr
    #        guardar: scores em X_val, best_params, features escolhidas, previsões de X_val

    # 4. MODELO FINAL
    #    best_params = tune(pipeline, X, y, inner_cv, ...)   # agora no dev completo
    #    final_model = pipeline com best_params, treinado em X

    # 5. devolver o dicionário

if __name__ == "__main__":
    main()