clear;
clc;
clf;
close all;

rng(42);

%% 1. Beállítások (zajszintek és lambda sweep)
odeRef = load("DCmotor_ODE45_reference_DelayedObserver.mat");
dt = odeRef.t(2) - odeRef.t(1);

noiseLevelTrainInput  = 0.05;  % tanító bemenet (TDL) szenzorzaja
noiseLevelTrainTarget = 0.001; % tanító céladat (és loadEq címke) zaja
noiseLevelTest        = 0.05;  % éles teszt szenzorzaja
useLoadInPinnDataLoss = true;  % true: a PINN data loss-ában is szerepel a loadEq

lambdaData        = 20;
lambdaPhysicsList = [0, 1, 5, 15, 40]; % arányok (Phys:Data): 0:20 (Sima NN), 1:20, 1:4, 3:4, 2:1
tauFilter         = 0.09;              % hangolt IIR referencia időállandó [s]
numAdamIterations = 20000;


%% 2. Tanító adatok generálása
iMeasInput = odeRef.y(:, 1)' + noiseLevelTrainInput * randn(size(odeRef.y(:, 1)'));
omegaMeasInput = odeRef.y(:, 2)' + noiseLevelTrainInput * randn(size(odeRef.y(:, 2)'));

if noiseLevelTrainTarget == noiseLevelTrainInput
    iMeasTarget = iMeasInput;
    omegaMeasTarget = omegaMeasInput;
else
    iMeasTarget = odeRef.y(:, 1)' + noiseLevelTrainTarget * randn(size(odeRef.y(:, 1)'));
    omegaMeasTarget = odeRef.y(:, 2)' + noiseLevelTrainTarget * randn(size(odeRef.y(:, 2)'));
end
U = odeRef.U';

dOmegaMeas = (omegaMeasTarget - [0, omegaMeasTarget(1:end-1)]) / dt;
loadEq = (odeRef.Kt * iMeasTarget - odeRef.b * omegaMeasTarget - odeRef.J * dOmegaMeas)';

xInput = [
    U(1:end);
    [U(1)*ones(1,1), U(1:end-1)];   [U(1)*ones(1,2), U(1:end-2)];   [U(1)*ones(1,3), U(1:end-3)];   [U(1)*ones(1,4), U(1:end-4)];
    [U(1)*ones(1,5), U(1:end-5)];   [U(1)*ones(1,6), U(1:end-6)];   [U(1)*ones(1,7), U(1:end-7)];   [U(1)*ones(1,8), U(1:end-8)];
    [U(1)*ones(1,9), U(1:end-9)];   [U(1)*ones(1,10), U(1:end-10)]; [U(1)*ones(1,11), U(1:end-11)]; [U(1)*ones(1,12), U(1:end-12)];
    [zeros(1,1), iMeasInput(1:end-1)];   [zeros(1,2), iMeasInput(1:end-2)];   [zeros(1,3), iMeasInput(1:end-3)];   [zeros(1,4), iMeasInput(1:end-4)];
    [zeros(1,5), iMeasInput(1:end-5)];   [zeros(1,6), iMeasInput(1:end-6)];   [zeros(1,7), iMeasInput(1:end-7)];   [zeros(1,8), iMeasInput(1:end-8)];
    [zeros(1,9), iMeasInput(1:end-9)];   [zeros(1,10), iMeasInput(1:end-10)]; [zeros(1,11), iMeasInput(1:end-11)]; [zeros(1,12), iMeasInput(1:end-12)];
    [zeros(1,1), omegaMeasInput(1:end-1)];   [zeros(1,2), omegaMeasInput(1:end-2)];   [zeros(1,3), omegaMeasInput(1:end-3)];   [zeros(1,4), omegaMeasInput(1:end-4)];
    [zeros(1,5), omegaMeasInput(1:end-5)];   [zeros(1,6), omegaMeasInput(1:end-6)];   [zeros(1,7), omegaMeasInput(1:end-7)];   [zeros(1,8), omegaMeasInput(1:end-8)];
    [zeros(1,9), omegaMeasInput(1:end-9)];   [zeros(1,10), omegaMeasInput(1:end-10)]; [zeros(1,11), omegaMeasInput(1:end-11)]; [zeros(1,12), omegaMeasInput(1:end-12)]
];

xScale = max(abs(xInput), [], 2);
xInput = dlarray(xInput ./ xScale, "CB");
yData2 = dlarray([iMeasTarget; omegaMeasTarget], "CB");
yData3 = dlarray([iMeasTarget; omegaMeasTarget; loadEq'], "CB");
yScale3 = max(abs(extractdata(yData3)), [], 2);
uData = dlarray(U, "CB");

if useLoadInPinnDataLoss
    yDataPINN = yData3;
else
    yDataPINN = yData2;
end


%% 3. Tesztprofil generálása (azonos 10 s-os nem látott profil)
U_test = @(t) 5 * (t < 3.0) + 10 * (t >= 3.0 & t < 7.0) + 7 * (t >= 7.0);
load_torque_test = @(t) 0 * (t < 1.5) + 0.05 * (t >= 1.5 & t < 4.5) + 0.12 * (t >= 4.5 & t < 8.0) + 0 * (t >= 8.0);

eqTest = @(t, y) [(U_test(t) - odeRef.R*y(1) - odeRef.Ke*y(2))/odeRef.L;
                  (odeRef.Kt*y(1) - odeRef.b*y(2) - load_torque_test(t))/odeRef.J;
                  y(2)];

tTestGrid = (0:dt:10)';
[tTest, yTest] = ode45(eqTest, tTestGrid, [0; 0; 0]);
UTest = U_test(tTest)';
loadTest = load_torque_test(tTest);

iMeasTest = yTest(:, 1)' + noiseLevelTest * randn(size(yTest(:, 1)'));
omegaMeasTest = yTest(:, 2)' + noiseLevelTest * randn(size(yTest(:, 2)'));

xInputTest = [
    UTest(1:end);
    [UTest(1)*ones(1,1), UTest(1:end-1)];   [UTest(1)*ones(1,2), UTest(1:end-2)];   [UTest(1)*ones(1,3), UTest(1:end-3)];   [UTest(1)*ones(1,4), UTest(1:end-4)];
    [UTest(1)*ones(1,5), UTest(1:end-5)];   [UTest(1)*ones(1,6), UTest(1:end-6)];   [UTest(1)*ones(1,7), UTest(1:end-7)];   [UTest(1)*ones(1,8), UTest(1:end-8)];
    [UTest(1)*ones(1,9), UTest(1:end-9)];   [UTest(1)*ones(1,10), UTest(1:end-10)]; [UTest(1)*ones(1,11), UTest(1:end-11)]; [UTest(1)*ones(1,12), UTest(1:end-12)];
    [zeros(1,1), iMeasTest(1:end-1)];   [zeros(1,2), iMeasTest(1:end-2)];   [zeros(1,3), iMeasTest(1:end-3)];   [zeros(1,4), iMeasTest(1:end-4)];
    [zeros(1,5), iMeasTest(1:end-5)];   [zeros(1,6), iMeasTest(1:end-6)];   [zeros(1,7), iMeasTest(1:end-7)];   [zeros(1,8), iMeasTest(1:end-8)];
    [zeros(1,9), iMeasTest(1:end-9)];   [zeros(1,10), iMeasTest(1:end-10)]; [zeros(1,11), iMeasTest(1:end-11)]; [zeros(1,12), iMeasTest(1:end-12)];
    [zeros(1,1), omegaMeasTest(1:end-1)];   [zeros(1,2), omegaMeasTest(1:end-2)];   [zeros(1,3), omegaMeasTest(1:end-3)];   [zeros(1,4), omegaMeasTest(1:end-4)];
    [zeros(1,5), omegaMeasTest(1:end-5)];   [zeros(1,6), omegaMeasTest(1:end-6)];   [zeros(1,7), omegaMeasTest(1:end-7)];   [zeros(1,8), omegaMeasTest(1:end-8)];
    [zeros(1,9), omegaMeasTest(1:end-9)];   [zeros(1,10), omegaMeasTest(1:end-10)]; [zeros(1,11), omegaMeasTest(1:end-11)]; [zeros(1,12), omegaMeasTest(1:end-12)]
];
xInputTest = dlarray(xInputTest ./ xScale, "CB");

% Hangolt IIR szűrő referencia
alpha = tauFilter / (tauFilter + dt);
iSmoothTest = zeros(size(iMeasTest));
omegaSmoothTest = zeros(size(omegaMeasTest));
iSmoothTest(1) = iMeasTest(1);
omegaSmoothTest(1) = omegaMeasTest(1);
for k = 2:length(tTest)
    iSmoothTest(k) = alpha * iSmoothTest(k-1) + (1 - alpha) * iMeasTest(k);
    omegaSmoothTest(k) = alpha * omegaSmoothTest(k-1) + (1 - alpha) * omegaMeasTest(k);
end
dOmegaSmoothTest = (omegaSmoothTest - [0, omegaSmoothTest(1:end-1)]) / dt;
loadEqFiltTest = (odeRef.Kt * iSmoothTest - odeRef.b * omegaSmoothTest - odeRef.J * dOmegaSmoothTest)';

stepMask = abs(tTest - 1.5) <= 0.10 | abs(tTest - 4.5) <= 0.10 | abs(tTest - 8.0) <= 0.10;
plateauMask = ~stepMask;
calcRMSE = @(est, ref) sqrt(mean((est - ref).^2));

iirAll     = calcRMSE(loadEqFiltTest, loadTest);
iirPlateau = calcRMSE(loadEqFiltTest(plateauMask), loadTest(plateauMask));
iirStep    = calcRMSE(loadEqFiltTest(stepMask), loadTest(stepMask));


%% 4. Közös kezdeti hálózat és lambda sweep futtatása
layers = [
    featureInputLayer(37)
    fullyConnectedLayer(16)
    tanhLayer
    fullyConnectedLayer(16)
    tanhLayer
    fullyConnectedLayer(16)
    tanhLayer
    fullyConnectedLayer(3)
];
netInit = dlnetwork(layers);

nRuns = length(lambdaPhysicsList);
rmseAllArr     = zeros(nRuns, 1);
rmsePlateauArr = zeros(nRuns, 1);
rmseStepArr    = zeros(nRuns, 1);
finalPhysArr   = zeros(nRuns, 1);
finalDataArr   = zeros(nRuns, 1);
trainTimeArr   = zeros(nRuns, 1);
loadPredAll    = zeros(length(tTest), nRuns);

for r = 1:nRuns
    lp = lambdaPhysicsList(r);
    fprintf("=== [%d/%d] lambdaPhysics = %.3g, lambdaData = %.3g ===\n", r, nRuns, lp, lambdaData);

    net = netInit;
    avgGrad = [];
    avgSqGrad = [];
    physVal = NaN;
    dataVal = NaN;

    tic;
    for iter = 1:numAdamIterations
        if iter <= 10000
            learningRate = 1e-3;
        elseif iter <= 15000
            learningRate = 3e-4;
        else
            learningRate = 1e-4;
        end

        if lp == 0
            [loss, gradients] = dlfeval(@modelLoss_DataOnlyNN, net, xInput, yData3, yScale3);
            dataVal = extractdata(loss);
            physVal = 0;
        else
            [loss, gradients, physicsLoss, dataLoss] = dlfeval(...
                @DCmotor_modelLoss_DelayedObserver, net, xInput, yDataPINN, dt,...
                odeRef.R, odeRef.L, odeRef.J, odeRef.b,...
                odeRef.Kt, odeRef.Ke, uData,...
                lp, lambdaData);
            physVal = extractdata(physicsLoss);
            dataVal = extractdata(dataLoss);
        end

        [net, avgGrad, avgSqGrad] = adamupdate(net, gradients, avgGrad, avgSqGrad, iter, learningRate);

        if mod(iter, 4000) == 0 || iter == 1
            fprintf("  Iter %5d | Total: %.5g | Phys: %.5g | Data: %.5g\n", ...
                iter, extractdata(loss), physVal, dataVal);
        end
    end
    trainTimeArr(r) = toc;
    finalPhysArr(r) = physVal;
    finalDataArr(r) = dataVal;

    yPredTest = extractdata(predict(net, xInputTest))';
    loadPred = yPredTest(:, 3);
    loadPredAll(:, r) = loadPred;

    rmseAllArr(r)     = calcRMSE(loadPred, loadTest);
    rmsePlateauArr(r) = calcRMSE(loadPred(plateauMask), loadTest(plateauMask));
    rmseStepArr(r)    = calcRMSE(loadPred(stepMask), loadTest(stepMask));

    fprintf("  Kész (%.1f s) -> Teljes: %.6f Nm | Plató: %.6f Nm | Lépcső: %.6f Nm\n\n", ...
        trainTimeArr(r), rmseAllArr(r), rmsePlateauArr(r), rmseStepArr(r));
end


%% 5. Összefoglaló táblázat kiírása és mentés
fprintf('============================================================================================================\n');
fprintf(' LAMBDA SWEEP ÖSSZEFOGLALÓ (Train In/Target: %.4f / %.4f | Test: %.4f | loadEq in PINN: %d)\n', ...
    noiseLevelTrainInput, noiseLevelTrainTarget, noiseLevelTest, useLoadInPinnDataLoss);
fprintf('============================================================================================================\n');
fprintf('%-12s | %-11s | %-11s | %-11s | %-10s | %-10s | %-14s\n', ...
    'lambdaPhys', 'Teljes [Nm]', 'Plató [Nm]', 'Lépcső [Nm]', 'Final Phys', 'Final Data', '(lp*P)/(ld*D)');
fprintf('------------------------------------------------------------------------------------------------------------\n');
for r = 1:nRuns
    lp = lambdaPhysicsList(r);
    weightedRatio = (lp * finalPhysArr(r)) / max(lambdaData * finalDataArr(r), eps);
    fprintf('%-12.3g | %11.6f | %11.6f | %11.6f | %10.4g | %10.4g | %14.4f\n', ...
        lp, rmseAllArr(r), rmsePlateauArr(r), rmseStepArr(r), ...
        finalPhysArr(r), finalDataArr(r), weightedRatio);
end
fprintf('------------------------------------------------------------------------------------------------------------\n');
fprintf('%-12s | %11.6f | %11.6f | %11.6f | %-10s | %-10s | %-14s\n', ...
    sprintf('IIR (%.2fs)', tauFilter), iirAll, iirPlateau, iirStep, '-', '-', '-');
fprintf('============================================================================================================\n');

save('DCmotor_Sweep_Lambda_DelayedObserver_results.mat', ...
    'lambdaData', 'lambdaPhysicsList', 'noiseLevelTrainInput', 'noiseLevelTrainTarget', ...
    'noiseLevelTest', 'useLoadInPinnDataLoss', 'tauFilter', ...
    'rmseAllArr', 'rmsePlateauArr', 'rmseStepArr', 'finalPhysArr', 'finalDataArr', ...
    'trainTimeArr', 'iirAll', 'iirPlateau', 'iirStep', 'tTest', 'loadTest', 'loadEqFiltTest', 'loadPredAll');


%% 6. Ábrázolás
figure('Name', 'Lambda Sweep - RMSE összehasonlítás');
xIdx = 1:nRuns;
xLabels = arrayfun(@(lp) sprintf('%.3g:%g', lp, lambdaData), lambdaPhysicsList, 'UniformOutput', false);

plot(xIdx, rmseAllArr, '-o', 'LineWidth', 1.8, 'MarkerSize', 7); hold on;
plot(xIdx, rmsePlateauArr, '-s', 'LineWidth', 1.5, 'MarkerSize', 6);
plot(xIdx, rmseStepArr, '-^', 'LineWidth', 1.5, 'MarkerSize', 6);
yline(iirAll, '--k', sprintf('IIR Teljes (%.4f)', iirAll), 'LineWidth', 1.2);
yline(iirStep, ':k', sprintf('IIR Lépcső (%.4f)', iirStep), 'LineWidth', 1.2);
xticks(xIdx);
xticklabels(xLabels);
xlabel('\lambda_{phys} : \lambda_{data}');
ylabel('Terhelőnyomaték RMSE [Nm]');
title(sprintf('Lambda arány hatása (In/Target/Test zaj: %.3f / %.3f / %.3f)', ...
    noiseLevelTrainInput, noiseLevelTrainTarget, noiseLevelTest));
legend('Teljes RMSE', 'Plató RMSE', 'Lépcső RMSE', 'Location', 'best');
grid on;

figure('Name', 'Lambda Sweep - Kinagyított lépcső (t = 4.5 s)');
zoomMask = tTest >= 4.2 & tTest <= 4.9;
plot(tTest(zoomMask), loadTest(zoomMask), 'k-', 'LineWidth', 2.0); hold on;
plot(tTest(zoomMask), loadEqFiltTest(zoomMask), 'k--', 'LineWidth', 1.4);
legEntries = {'ODE45 (igaz)', sprintf('IIR (\\tau=%.2fs)', tauFilter)};
for r = 1:nRuns
    plot(tTest(zoomMask), loadPredAll(zoomMask, r), 'LineWidth', 1.3);
    legEntries{end+1} = sprintf('\\lambda_{phys}=%.3g (RMSE=%.4f)', lambdaPhysicsList(r), rmseAllArr(r)); %#ok<SAGROW>
end
xlabel('Idő [s]');
ylabel('Terhelés [Nm]');
title('Terhelésugrás követése különböző \lambda_{phys} értékeknél');
legend(legEntries, 'Location', 'best');
grid on;

disp("Lambda sweep lefutott :)");


%% Segédfüggvény a fizika nélküli esethez (lambdaPhysics == 0)
function [loss, gradients] = modelLoss_DataOnlyNN(net, xInput, yDataNN, yScaleNN)
    x = forward(net, xInput);
    loss = mean(((x - yDataNN) ./ yScaleNN).^2, "all");
    [gradients] = dlgradient(loss, net.Learnables);
end
