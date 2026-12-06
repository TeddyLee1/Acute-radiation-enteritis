
# ===  === 14种机器学习-DCA-SHAP解释-性能折线-ROC诊断-AUC森林图-临床影响曲线-校准曲线-残差图升级版 ===
  setwd("F:/huaxi/result_end/0+1 vs2/Tgroup/ML")



# 安装所需包（如未安装）
packages <- c("caret", "Boruta", "pROC", "catboost", "lightgbm", "uwot", "MASS")
for(pkg in packages){
  if(!require(pkg, character.only=TRUE)) {
    install.packages(pkg, dependencies=TRUE)
    library(pkg, character.only=TRUE)
  }
}
devtools::install_github("souravc83/fastAdaboost")

# 读取训练集和验证集
train_df <- read.csv("T_filtered_otutab.csv", header=TRUE, stringsAsFactors=FALSE)
test_df  <- read.csv("C_filtered_otutab.csv", header=TRUE, stringsAsFactors=FALSE)

# 检查数据维度和列名
dim(train_df); dim(test_df)
colnames(train_df)[1:5]; tail(colnames(train_df), 5)  # 查看部分特征名称


# 提取和因子化标签列，移除样本ID列
train_df$OS <- factor(train_df$OS, levels=c(0, 1))  # 将0/1转换为因子类别
test_df$OS  <- factor(test_df$OS, levels=c(0, 1))
train_df$Sample <- NULL  # 移除样本ID列
test_df$Sample <- NULL

# 提取训练集和验证集的特征矩阵与标签向量
train_features <- train_df[, setdiff(names(train_df), "OS")]
train_labels   <- train_df$OS
test_features  <- test_df[, setdiff(names(test_df), "OS")]
test_labels    <- test_df$OS

# 对OTU特征进行中心化和标准化
preProc <- preProcess(train_features, method=c("center", "scale"))
train_scaled <- predict(preProc, train_features)
test_scaled  <- predict(preProc, test_features)

# 将缩放后的数据与标签重新组合成数据框，供后续分析使用
train_scaled_df <- data.frame(train_scaled, OS=train_labels)
test_scaled_df  <- data.frame(test_scaled,  OS=test_labels)

# 查看预处理后数据的一些统计描述
summary(train_scaled_df$OTU_1245)  # 示例: 查看某个特征的均值是否接近0，标准差接近1
table(train_scaled_df$OS)         # 查看训练集类别分布
table(test_scaled_df$OS)          # 查看验证集类别分布


# 对训练集数据执行PCA
pca_res <- prcomp(train_scaled, center=FALSE, scale.=FALSE)  # 数据已预处理过，无需再次中心化/标准化
summary(pca_res)$importance[, 1:5]  # 显示前5个主成分的方差解释比例

# 提取前两个主成分得分
train_pc_scores <- data.frame(PC1 = pca_res$x[,1], PC2 = pca_res$x[,2], OS=train_labels)

# 计算累计方差解释，以确定保留主成分数目
cum_var <- cumsum(summary(pca_res)$importance[2, ])
num_pc <- which(cum_var >= 0.90)[1]  # 找到解释90%方差所需的主成分数
cat("为解释90%方差，需要主成分数:", num_pc, "\n")

# 留一法交叉验证：评估不同主成分数量的分类AUC
library(pROC)
pc_auc <- c()
for(k in 1:num_pc){
  # 提取前k个主成分分数作为特征
  pc_train_data <- data.frame(pca_res$x[, 1:k], OS=train_labels)
  # 简单使用逻辑回归在留一法下评估AUC
  preds <- rep(NA, nrow(pc_train_data))
  for(i in 1:nrow(pc_train_data)){
    train_fold <- pc_train_data[-i, ]
    test_fold  <- pc_train_data[i, , drop=FALSE]
    glm_model  <- glm(OS ~ ., data=train_fold, family=binomial)
    prob       <- predict(glm_model, newdata=test_fold, type="response")
    preds[i]   <- prob
  }
  roc_obj <- roc(train_labels, preds, levels=c("0","1"), direction=">")
  pc_auc[k] <- auc(roc_obj)
}
# 输出不同PC数目的LOOCV AUC
auc_df <- data.frame(PC_Count=1:length(pc_auc), LOOCV_AUC=pc_auc)
print(auc_df)
best_pc <- which.max(pc_auc)
cat("LOOCV最大AUC对应的主成分数:", best_pc, " AUC=", max(pc_auc), "\n")

# Boruta随机森林特征选择
# 
# Boruta方法利用随机森林评估特征的重要性，
# 并通过与随机“影子特征”对比来判断每个特征的重要性是否显著高于随机水平。
# 我们在训练集上应用Boruta算法来筛选出与OS分组显著相关的OTU特征。
# 该过程内部使用随机森林并进行多次迭代直至收敛，
# 所选择的特征被认为在区分OS类别上具有稳定贡献。

set.seed(123)
boruta_res <- Boruta(OS ~ ., data=train_scaled_df, pValue=0.01, maxRuns=500, doTrace=0)
# 对Boruta结果进行整理
final_boruta <- TentativeRoughFix(boruta_res)
selected_features <- getSelectedAttributes(final_boruta, withTentative=FALSE)
cat("Boruta确认选出的特征有", length(selected_features), "个:\n")
print(selected_features)

# 查看各特征的重要性评估统计
boruta_imp <- attStats(final_boruta)
boruta_imp[selected_features, c("meanImp", "medianImp", "normHits")]

# 使用Boruta筛选的特征子集
features_final <- selected_features
train_final <- train_scaled_df[, c(features_final, "OS")]
test_final  <- test_scaled_df[, c(features_final, "OS")]

# 准备结果存储数据结构
model_list <- list()        # 保存模型对象
metrics_df <- data.frame(Model=character(), 
                         AUC_train=numeric(), AUC_test=numeric(),
                         Sens_train=numeric(), Sens_test=numeric(),
                         Spec_train=numeric(), Spec_test=numeric(),
                         F1_train=numeric(),   F1_test=numeric(), 
                         stringsAsFactors=FALSE)
roc_train_list <- list(); roc_test_list <- list()  # 保存ROC对象以备绘制曲线
preds_test_df <- data.frame(OS=test_final$OS)      # 用于DCA的验证集预测概率

# 统一的训练控制: 使用5折交叉验证调参（或留一法，如需更严格评估）
ctrl_cv <- trainControl(method="cv", number=5, classProbs=TRUE, summaryFunction=twoClassSummary)

print(selected_features)
 [1] "OTU_1245" "OTU_335"  "OTU_346"  "OTU_316"  "OTU_769"  "OTU_61"   "OTU_1523"
 [8] "OTU_166"  "OTU_182"  "OTU_119"  "OTU_627"  "OTU_218" 