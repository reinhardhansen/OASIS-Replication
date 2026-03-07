%% Description
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
% This matlab code runs the VAR to derive the Covariance Matrix
% written by Yan Qian, supervised by Neville Francis
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

clc; 
clear all;

%% Data Input
% GDPC1: Real Gross Domestic Product
% 1947-Q1 - 2018-Q2, Quarterly
temp = readtable('GDPC1.csv', 'Delimiter', ',');
X1 = temp.GDPC1; % Y
X0 = temp.DATE;
clear temp;

% PCECC96: Real Personal Consumption Expenditures
% 1947-Q1 - 2018-Q2, Quarterly
temp = readtable('PCECC96.csv', 'Delimiter', ',');
X2 = temp.PCECC96; % C
clear temp;

% GDPDEF: Gross Domestic Product: Implicit Price Deflator
% 1947-Q1 - 2018-Q2, Quarterly
temp = readtable('GDPDEF.csv', 'Delimiter', ',');
X3 = temp.GDPDEF; % P
clear temp;

% GPDIC1: Real Gross Private Domestic Investment
% 1947-Q1 - 2018-Q2, Quarterly
temp = readtable('GPDIC1.csv', 'Delimiter', ',');
X4 = temp.GPDIC1; % I
clear temp;

% M2SL: M2 Money Stock
% 1959-01-01 - 2018-08-01, Monthly
temp = readtable('M2SL.csv', 'Delimiter', ',');
X5 = temp.M2SL; % M
clear temp;

% FEDFUNDS: Effective Federal Funds Rate
% 1954-07-01 - 2018-08-01, Monthly
temp = readtable('FEDFUNDS.csv', 'Delimiter', ',');
X6 = temp.FEDFUNDS; % Rf
clear temp;

% M1SL: M1 Money Stock   
% 1959-01-01 - 2018-08-01, Monthly
temp = readtable('M1SL.csv', 'Delimiter', ',');
X7 = temp.M1SL; % M1
clear temp;

% MCOILWTICO: Crude Oil Prices: West Texas Intermediate (WTI)
% 1986-01-01 - 2018-08-01, Monthly
temp = readtable('MCOILWTICO.csv', 'Delimiter', ',');
X8 = temp.MCOILWTICO; % Poil
clear temp;

% CPIAUCSL: Consumer Price Index for All Urban Consumers: All Items
% 1947-01 - 2018-08, Monthly
temp = readtable('CPIAUCSL.csv', 'Delimiter', ',');
X9 = temp.CPIAUCSL; % CPI
clear temp;

% First dataset
% Quarterly data from 1959Q1 to 2018Q2
GDP = X1(49:286);
CPI = X3(49:286);
date = X0(49:286);
M2 = zeros(238,1);
for i = 1:238
    M2(i) = X5(i + (i-1)*2);
end
FFR = zeros(238,1);
for i = 1:238
    FFR(i) = X6(i + (i-1)*2 + 54);
end
data1 = [GDP, CPI, M2, FFR];
%data1 = data1(1:200,:); %% remove ZLB period
Table1 = table(date, GDP, CPI, M2, FFR);

%% Data Preparation
% transform level term to percentage term (except FFR)
for i = 1:3
     data(:,i) = 100 * (log(data1(2:end,i))-log(data1(1:end-1,i)));
end
data(:,4) = data1(2:end,4);

% Number of Variables
N = 4; 
% Number of Lags
P = 4; 
% Effective sample size
T = size(data,1) - P; 
% Monetary policy tool indicator, MPT=3 is also possible
MPI = 4; % or MPI = 4;

% set up full data
dataY = data(P+1:end,:);
dataX = ones(T,1);
for j=1:P
    dataX = [dataX, data(P+1-j:end-j,:)];
end

Y = dataY';
X = dataX';

%% VAR (OLS)
B = Y / X;
% dimension: Y is 4*T, B is T*(1+4P), X is (1+4P)*T

% isolate the coefficient of constant term and each lag
PHI0 = B(:,1);
PHI = cell(P,1);
for k = 1:P
   PHI{k} = B(:, 2+(k-1)*N:N+1+(k-1)*N ); 
end

% reduced form residuals
Y_hat = B * X;
U = Y - Y_hat;

% estimate covariance matrix of U
COV = (T - N*P - 1) \ U * U';

