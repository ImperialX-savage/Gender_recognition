import subprocess
import pandas as pd
import xgboost as xgb

subprocess.call ("D:\Data_Science_projects\gender-recognition-by-voice-master\Application\ExtractFeatures.R", shell=True) #for feature extraction from R file

features_to_use = ["meanfreq","sd","median","Q25","Q75","IQR","skew","kurt","sp.ent","sfm","mode","centroid","meanfun","minfun","maxfun","meandom","mindom","maxdom","dfrange","modindx"]

test_df = pd.read_csv('D:\Data_Science_projects\gender-recognition-by-voice-master\Data\Brian-Acoustics.csv')

test_X = test_df[features_to_use]
xgtest = xgb.DMatrix(test_X) ## convert to xgboost matrix which is optimized for xgboost

model = xgb.Booster({'nthread':4})
model.load_model("voice-gender.model")

pred_test_y = model.predict(xgtest)

if pred_test_y >= 0.5:
    print ("male")

else:
    print ("female")
