# Code to derive the Covariance Matrix 
# updated by Neville Francis, October 2025

#this code computes forecast of times series model for US Unemployment Rate

install.packages("readxl")
#install.packages("dynlm")

library(readxl)

# Loading
# xls files
my_data <- read_excel("MPRdata.xlsx")


library(vars)
VAR_est <- VAR(y = my_data, p = 4, type = 'const')
summary(VAR_est)

#residuals(VAR_est)
#cov <- var(residuals(VAR_est))


                 
                 
