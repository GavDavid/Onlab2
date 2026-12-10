%% ========================================================================
%  DC MOTOR - NEMLINEÁRIS SÚRLÓDÁS BENCHMARK FUTTATÓ SCRIPT
%  ========================================================================
%  Ez a script a nemlineáris súrlódású DC motor modellre (netPINN + netFric)
%  futtatja le a kiválasztott zajszint-forgatókönyveket, összevetve a
%  nyers egyenlettel, az IIR szűrt egyenlettel és a fizika nélküli sima NN-nel
%  (mindegyik az üresjárati szakaszból becsült lineáris b_lin-t használja).
%
%  HASZNÁLAT:
%    1) Lent az "1. BEÁLLÍTÁSOK" részben kapcsold be/ki (enabled = true/false)
%       a futtatni kívánt forgatókönyveket, vagy módosítsd a zajszinteket.
%    2) Indítsd el a scriptet. Minden forgatókönyv azonnal mentésre kerül a
%       'benchmark_results_nonlin' mappába (.mat + közös .csv összesítő).
%  ========================================================================

clear;
clc;
close all;

%% 1. BEÁLLÍTÁSOK (ITT TUDOD EGYSZERŰEN ÁLLÍTANI A MÉRÉSEKET)

% --- Közös tanítási hiperparaméterek ---
numAdamIterations = 20000;  % Adam iterációk száma
lambdaPhysics     = 1;      % Fizika loss súlya
lambdaData        = 20;     % Adat + üresjárati (M_L = 0) loss súlya
randomSeed        = 23;     % Fix seed: reprodukálható zaj és kezdősúlyok
unloadedDuration  = 3.0;    % Üresjárati kalibrációs szakasz hossza [s]

% --- Kimeneti mappa ---
outputFolder = "benchmark_results_nonlin";

% --- Forgatókönyvek listája ---
%   enabled          : true = lefuttatja, false = kihagyja
%   name             : fájlnévhez használt rövid azonosító
%   label            : szép név a kiíráshoz
%   trainInputNoise  : tanító TDL bemenet szenzorzaja (sigma)
%   trainTargetNoise : tanító céladat (és b_lin kalibráció) zaja (sigma)
%   testNoise        : éles tesztprofil szenzorzaja (sigma)
%   tauFilter        : IIR szűrő időállandó [s]

scenarios = [ ...
    struct( ...
        'enabled',          true, ...
        'name',             "nonlin1_nominal", ...
        'label',            "1. Nominális nemlineáris súrlódás (0.01 / 0.01 -> 0.01)", ...
        'trainInputNoise',  0.01, ...
        'trainTargetNoise', 0.01, ...
        'testNoise',        0.01, ...
        'tauFilter',        0.03), ...
    struct( ...
        'enabled',          true, ...
        'name',             "nonlin2_denoising", ...
        'label',            "2. Próbapadi denoising (0.05 / 0.001 -> 0.05)", ...
        'trainInputNoise',  0.05, ...
        'trainTargetNoise', 0.001, ...
        'testNoise',        0.05, ...
        'tauFilter',        0.09), ...
    struct( ...
        'enabled',          false, ... % Opcionális: állítsd true-ra, ha ezt is akarod!
        'name',             "nonlin3_high_noise", ...
        'label',            "3. Nagy zaj mindenhol (0.05 / 0.05 -> 0.05)", ...
        'trainInputNoise',  0.05, ...
        'trainTargetNoise', 0.05, ...
        'testNoise',        0.05, ...
        'tauFilter',        0.09) ...
];


%% 2. MOTOR PARAMÉTEREK ÉS REFERENCIA SZIMULÁCIÓK (TANÍTÓ + TESZT)

R  = 2.0;
L  = 0.5;
J  = 0.02;
Kt = 0.1;
Ke = 0.1;

% Valódi (ismeretlen) nemlineáris súrlódási karakterisztika:
% Coulomb + viszkózus + négyzetes közegellenállás
friction = @(w) 0.08 * tanh(10 * w) + 0.03 * w + 0.05 * w .* abs(w);

% Tanító profil (12 s, első 3 s üresjárat: M_L = 0)
tSpan = linspace(0, 12, 1201);
dt    = tSpan(2) - tSpan(1);

U_train = @(t) 12 * (t < 1.5) + 3 * (t >= 1.5 & t < 3.0) + 8 * (t >= 3.0 & t < 5.0) + ...
               12 * (t >= 5.0 & t < 7.0) + 6 * (t >= 7.0 & t < 9.0) + 10 * (t >= 9.0 & t < 10.5) + 6 * (t >= 10.5);
load_train = @(t) 0 * (t < unloadedDuration) + 0.10 * (t >= unloadedDuration & t < 5.5) + 0.18 * (t >= 5.5 & t < 8.0) + ...
                  0.05 * (t >= 8.0 & t < 10.0) + 0.14 * (t >= 10.0 & t < 11.2) + 0 * (t >= 11.2);

eqTrain = @(t, y) [(U_train(t) - R*y(1) - Ke*y(2))/L;
                   (Kt*y(1) - friction(y(2)) - load_train(t))/J;
                   y(2)];

[tTrain, yTrain] = ode45(eqTrain, tSpan, [0; 0; 0]);
UTrain      = U_train(tTrain)';
loadTrain   = load_train(tTrain);
unloadedIdx = (tTrain' < unloadedDuration);

% Nem látott tesztprofil (10 s)
tTestSpan = linspace(0, 10, 1001);
U_test = @(t) 4 * (t < 3.0) + 11 * (t >= 3.0 & t < 7.0) + 5 * (t >= 7.0);
load_torque_test = @(t) 0 * (t < 1.5) + 0.05 * (t >= 1.5 & t < 4.5) + 0.12 * (t >= 4.5 & t < 8.0) + 0 * (t >= 8.0);

eqTest = @(t, y) [(U_test(t) - R*y(1) - Ke*y(2))/L;
                  (Kt*y(1) - friction(y(2)) - load_torque_test(t))/J;
                  y(2)];

[tTest, yTest] = ode45(eqTest, tTestSpan, [0; 0; 0]);
UTest    = U_test(tTest)';
loadTest = load_torque_test(tTest);

stepMask    = abs(tTest - 1.5) <= 0.10 | abs(tTest - 4.5) <= 0.10 | abs(tTest - 8.0) <= 0.10;
plateauMask = ~stepMask;
calcRMSE    = @(est, ref) sqrt(mean((est - ref).^2));

if ~isfolder(outputFolder)
    mkdir(outputFolder);
end


%% 3. FORGATÓKÖNYVEK FUTTATÁSA

summaryRows = {};
enabledIdx  = find([scenarios.enabled]);
fprintf("Összesen %d engedélyezett nemlineáris súrlódás forgatókönyv fog lefutni.\n\n", numel(enabledIdx));

for runPos = 1:numel(enabledIdx)
    sc = scenarios(enabledIdx(runPos));

    fprintf("=================================================================================\n");
    fprintf("[%d/%d] %s\n", runPos, numel(enabledIdx), sc.label);
    fprintf("=================================================================================\n");

    rng(randomSeed);

    % --- 3.1 Zajos tanító adatok ---
    iMeasInput     = yTrain(:, 1)' + sc.trainInputNoise * randn(size(yTrain(:, 1)'));
    omegaMeasInput = yTrain(:, 2)' + sc.trainInputNoise * randn(size(yTrain(:, 2)'));

    if sc.trainTargetNoise == sc.trainInputNoise
        iMeasTarget     = iMeasInput;
        omegaMeasTarget = omegaMeasInput;
    else
        iMeasTarget     = yTrain(:, 1)' + sc.trainTargetNoise * randn(size(yTrain(:, 1)'));
        omegaMeasTarget = yTrain(:, 2)' + sc.trainTargetNoise * randn(size(yTrain(:, 2)'));
    end

    % --- 3.2 Klasszikus lineáris b_lin becslése az üresjárati szakaszból ---
    [iSmoothTrain, omegaSmoothTrain] = applyFirstOrderIIRStates(iMeasTarget, omegaMeasTarget, dt, sc.tauFilter);
    dOmegaSmoothTrain = (omegaSmoothTrain - [0, omegaSmoothTrain(1:end-1)]) / dt;

    calIdx      = find(unloadedIdx);
    tauFricMeas = Kt * iSmoothTrain(calIdx) - J * dOmegaSmoothTrain(calIdx);
    b_lin       = tauFricMeas / omegaSmoothTrain(calIdx);
    fprintf("  Üresjáratból becsült lineáris súrlódás (b_lin): %.4f Nm*s/rad\n", b_lin);

    dOmegaMeasTrain = (omegaMeasTarget - [0, omegaMeasTarget(1:end-1)]) / dt;
    loadEqTrain     = (Kt * iMeasTarget - b_lin * omegaMeasTarget - J * dOmegaMeasTrain)';

    % --- 3.3 TDL bemenet és normalizálás ---
    xInputRaw = buildTDLInput(UTrain, iMeasInput, omegaMeasInput);
    xScale    = max(abs(xInputRaw), [], 2);
    xInput    = dlarray(xInputRaw ./ xScale, "CB");

    yData    = dlarray([iMeasTarget; omegaMeasTarget], "CB");
    uData    = dlarray(UTrain, "CB");
    yDataNN  = dlarray([iMeasTarget; omegaMeasTarget; loadEqTrain'], "CB");
    yScaleNN = max(abs(extractdata(yDataNN)), [], 2);

    % --- 3.4 Hálózatok inicializálása ---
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

    fricLayers = [
        featureInputLayer(1)
        fullyConnectedLayer(8)
        tanhLayer
        fullyConnectedLayer(8)
        tanhLayer
        fullyConnectedLayer(1)
    ];
    netFric = dlnetwork(fricLayers);

    % --- 3.5 Kettős hálózatú PINN (netPINN + netFric) tanítása ---
    fprintf("  -> 1/2: PINN + netFric tanítása...\n");
    netPINN       = netInit;
    avgGradPINN   = [];
    avgSqGradPINN = [];
    avgGradFric   = [];
    avgSqGradFric = [];
    lossHistPINN  = zeros(numAdamIterations, 3);

    tStart = tic;
    for iter = 1:numAdamIterations
        lr = getLearningRate(iter);

        [loss, gradNet, gradFric, physicsLoss, dataLoss] = dlfeval( ...
            @DCmotor_modelLoss_NonlinearFriction, netPINN, netFric, xInput, yData, unloadedIdx, dt, ...
            R, L, J, Kt, Ke, uData, lambdaPhysics, lambdaData);

        [netPINN, avgGradPINN, avgSqGradPINN] = adamupdate(netPINN, gradNet, avgGradPINN, avgSqGradPINN, iter, lr);
        [netFric, avgGradFric, avgSqGradFric] = adamupdate(netFric, gradFric, avgGradFric, avgSqGradFric, iter, lr);

        lossHistPINN(iter, :) = [extractdata(loss), extractdata(physicsLoss), extractdata(dataLoss)];

        if mod(iter, 5000) == 0 || iter == 1
            fprintf("     PINN Iter %5d | Total: %.5g | Phys: %.5g | Data: %.5g\n", ...
                iter, lossHistPINN(iter, 1), lossHistPINN(iter, 2), lossHistPINN(iter, 3));
        end
    end
    trainTimePINN = toc(tStart);
    fprintf("     PINN + netFric tanítási idő: %.2f s\n", trainTimePINN);

    % --- 3.6 Fizika nélküli sima NN tanítása (b_lin alapú loadEq-val) ---
    fprintf("  -> 2/2: Sima NN (fizika nélkül, b_lin) tanítása...\n");
    netNN       = netInit;
    avgGradNN   = [];
    avgSqGradNN = [];
    lossHistNN  = zeros(numAdamIterations, 1);

    tStart = tic;
    for iter = 1:numAdamIterations
        lr = getLearningRate(iter);

        [lossNN, gradNN] = dlfeval(@modelLoss_DataOnlyNN, netNN, xInput, yDataNN, yScaleNN);
        [netNN, avgGradNN, avgSqGradNN] = adamupdate(netNN, gradNN, avgGradNN, avgSqGradNN, iter, lr);

        lossHistNN(iter) = extractdata(lossNN);

        if mod(iter, 5000) == 0 || iter == 1
            fprintf("     Sima NN Iter %5d | Data Loss: %.5g\n", iter, lossHistNN(iter));
        end
    end
    trainTimeNN = toc(tStart);
    fprintf("     Sima NN tanítási idő: %.2f s\n", trainTimeNN);

    % --- 3.7 Kiértékelés a nem látott tesztprofilon ---
    iMeasTest     = yTest(:, 1)' + sc.testNoise * randn(size(yTest(:, 1)'));
    omegaMeasTest = yTest(:, 2)' + sc.testNoise * randn(size(yTest(:, 2)'));

    xInputTestRaw = buildTDLInput(UTest, iMeasTest, omegaMeasTest);
    xInputTest    = dlarray(xInputTestRaw ./ xScale, "CB");

    % 1) Nyers egyenlet (b_lin)
    dOmegaMeasTest = (omegaMeasTest - [0, omegaMeasTest(1:end-1)]) / dt;
    loadEqTest     = (Kt * iMeasTest - b_lin * omegaMeasTest - J * dOmegaMeasTest)';

    % 2) IIR szűrt egyenlet (b_lin)
    [iSmoothTest, omegaSmoothTest] = applyFirstOrderIIRStates(iMeasTest, omegaMeasTest, dt, sc.tauFilter);
    dOmegaSmoothTest = (omegaSmoothTest - [0, omegaSmoothTest(1:end-1)]) / dt;
    loadEqFiltTest   = (Kt * iSmoothTest - b_lin * omegaSmoothTest - J * dOmegaSmoothTest)';

    % 3) Sima NN és 4) PINN
    yNNTest      = extractdata(predict(netNN, xInputTest))';
    loadNNTest   = yNNTest(:, 3);
    yPINNTest    = extractdata(predict(netPINN, xInputTest))';
    loadPINNTest = yPINNTest(:, 3);

    % Súrlódási karakterisztika kiértékelése a működési sebességtartományon
    omegaScale   = max(abs(omegaMeasTarget));
    omegaGrid    = linspace(0, max(yTest(:, 2)), 200);
    fricTrueGrid = friction(omegaGrid);
    fricLinGrid  = b_lin * omegaGrid;
    fricPINNGrid = double(extractdata(predict(netFric, dlarray(omegaGrid / omegaScale, "CB"))));

    % --- 3.8 Metrikák ---
    metrics = struct();
    metrics.b_lin      = b_lin;
    metrics.fric_lin   = calcRMSE(fricLinGrid, fricTrueGrid);
    metrics.fric_pinn  = calcRMSE(fricPINNGrid, fricTrueGrid);
    metrics.load_raw   = [calcRMSE(loadEqTest, loadTest),     calcRMSE(loadEqTest(plateauMask), loadTest(plateauMask)),     calcRMSE(loadEqTest(stepMask), loadTest(stepMask))];
    metrics.load_iir   = [calcRMSE(loadEqFiltTest, loadTest), calcRMSE(loadEqFiltTest(plateauMask), loadTest(plateauMask)), calcRMSE(loadEqFiltTest(stepMask), loadTest(stepMask))];
    metrics.load_nn    = [calcRMSE(loadNNTest, loadTest),     calcRMSE(loadNNTest(plateauMask), loadTest(plateauMask)),     calcRMSE(loadNNTest(stepMask), loadTest(stepMask))];
    metrics.load_pinn  = [calcRMSE(loadPINNTest, loadTest),   calcRMSE(loadPINNTest(plateauMask), loadTest(plateauMask)),   calcRMSE(loadPINNTest(stepMask), loadTest(stepMask))];
    metrics.state_nn   = [calcRMSE(yNNTest(:, 1), yTest(:, 1)),   calcRMSE(yNNTest(:, 2), yTest(:, 2))];
    metrics.state_pinn = [calcRMSE(yPINNTest(:, 1), yTest(:, 1)), calcRMSE(yPINNTest(:, 2), yTest(:, 2))];

    fprintf("\n  EREDMÉNYEK (%s | b_lin = %.4f):\n", sc.name, b_lin);
    fprintf("  Súrlódás RMSE -> Lineáris: %.6f Nm | PINN (netFric): %.6f Nm\n", metrics.fric_lin, metrics.fric_pinn);
    fprintf("  %-28s | %-10s | %-10s | %-10s\n", "Módszer", "M_L Telj.", "M_L Plató", "M_L Lépcső");
    fprintf("  --------------------------------------------------------------------\n");
    fprintf("  %-28s | %10.6f | %10.6f | %10.6f\n", "1. Nyers egyenlet (b_lin)", metrics.load_raw(1), metrics.load_raw(2), metrics.load_raw(3));
    fprintf("  %-28s | %10.6f | %10.6f | %10.6f\n", "2. IIR szűrt (b_lin)",      metrics.load_iir(1), metrics.load_iir(2), metrics.load_iir(3));
    fprintf("  %-28s | %10.6f | %10.6f | %10.6f\n", "3. Sima NN (b_lin)",        metrics.load_nn(1),  metrics.load_nn(2),  metrics.load_nn(3));
    fprintf("  %-28s | %10.6f | %10.6f | %10.6f\n\n", "4. PINN + netFric",       metrics.load_pinn(1), metrics.load_pinn(2), metrics.load_pinn(3));

    % --- 3.9 Mentés .mat fájlba ---
    result = struct();
    result.scenario        = sc;
    result.hyperparams     = struct('numAdamIterations', numAdamIterations, ...
                                    'lambdaPhysics', lambdaPhysics, ...
                                    'lambdaData', lambdaData, ...
                                    'randomSeed', randomSeed, ...
                                    'unloadedDuration', unloadedDuration, ...
                                    'dt', dt);
    result.b_lin           = b_lin;
    result.trainTimePINN   = trainTimePINN;
    result.trainTimeNN     = trainTimeNN;
    result.lossHistPINN    = lossHistPINN;
    result.lossHistNN      = lossHistNN;
    result.tTest           = tTest;
    result.yTest           = yTest;
    result.UTest           = UTest;
    result.loadTest        = loadTest;
    result.iMeasTest       = iMeasTest;
    result.omegaMeasTest   = omegaMeasTest;
    result.loadEqTest      = loadEqTest;
    result.loadEqFiltTest  = loadEqFiltTest;
    result.yNNTest         = yNNTest;
    result.yPINNTest       = yPINNTest;
    result.omegaGrid       = omegaGrid;
    result.fricTrueGrid    = fricTrueGrid;
    result.fricLinGrid     = fricLinGrid;
    result.fricPINNGrid    = fricPINNGrid;
    result.metrics         = metrics;

    outFile = fullfile(outputFolder, sc.name + ".mat");
    save(outFile, "result");
    fprintf("  Elmentve: %s\n\n", outFile);

    summaryRows(end+1, :) = { ...
        char(sc.name), sc.trainInputNoise, sc.trainTargetNoise, sc.testNoise, sc.tauFilter, b_lin, ...
        metrics.fric_lin, metrics.fric_pinn, ...
        metrics.load_raw(1), metrics.load_iir(1), metrics.load_nn(1), metrics.load_pinn(1), ...
        metrics.load_iir(2), metrics.load_pinn(2), metrics.load_iir(3), metrics.load_pinn(3), ...
        trainTimeNN, trainTimePINN ...
    }; %#ok<SAGROW>
end


%% 4. ÖSSZESÍTŐ MENTÉSE

if ~isempty(summaryRows)
    summaryTable = cell2table(summaryRows, 'VariableNames', { ...
        'Scenario', 'TrainInNoise', 'TrainTgtNoise', 'TestNoise', 'TauFilter', 'b_lin', ...
        'FricRMSE_Lin', 'FricRMSE_PINN', ...
        'LoadAll_Raw', 'LoadAll_IIR', 'LoadAll_NN', 'LoadAll_PINN', ...
        'LoadPlat_IIR', 'LoadPlat_PINN', 'LoadStep_IIR', 'LoadStep_PINN', ...
        'TimeNN_s', 'TimePINN_s'});

    disp("=== NEMLINEÁRIS SÚRLÓDÁS ÖSSZESÍTŐ ===");
    disp(summaryTable);

    save(fullfile(outputFolder, "all_scenarios_summary.mat"), "summaryTable");
    writetable(summaryTable, fullfile(outputFolder, "all_scenarios_summary.csv"));
end

disp("Minden nemlineáris súrlódás benchmark lefutott!");


%% ========================================================================
%  SEGÉDFÜGGVÉNYEK
%  ========================================================================

function lr = getLearningRate(iter)
    if iter <= 10000
        lr = 1e-3;
    elseif iter <= 15000
        lr = 3e-4;
    else
        lr = 1e-4;
    end
end

function xInput = buildTDLInput(U, iSig, omegaSig)
    N = numel(U);
    xInput = zeros(37, N);
    xInput(1, :) = U;
    for d = 1:12
        xInput(1 + d, :)  = [U(1) * ones(1, d), U(1:end-d)];
        xInput(13 + d, :) = [zeros(1, d),       iSig(1:end-d)];
        xInput(25 + d, :) = [zeros(1, d),       omegaSig(1:end-d)];
    end
end

function [iSmooth, omegaSmooth] = applyFirstOrderIIRStates(iMeas, omegaMeas, dt, tauFilter)
    alpha = tauFilter / (tauFilter + dt);
    N = numel(iMeas);
    iSmooth = zeros(1, N);
    omegaSmooth = zeros(1, N);
    iSmooth(1) = iMeas(1);
    omegaSmooth(1) = omegaMeas(1);
    for k = 2:N
        iSmooth(k)     = alpha * iSmooth(k-1)     + (1 - alpha) * iMeas(k);
        omegaSmooth(k) = alpha * omegaSmooth(k-1) + (1 - alpha) * omegaMeas(k);
    end
end

function [loss, gradients] = modelLoss_DataOnlyNN(net, xInput, yDataNN, yScaleNN)
    x = forward(net, xInput);
    loss = mean(((x - yDataNN) ./ yScaleNN).^2, "all");
    gradients = dlgradient(loss, net.Learnables);
end
