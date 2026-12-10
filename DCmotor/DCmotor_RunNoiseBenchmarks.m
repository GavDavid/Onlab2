%% ========================================================================
%  DC MOTOR - DELAYED OBSERVER ZAJSZINT BENCHMARK FUTTATÓ SCRIPT
%  ========================================================================
%  Ez a script a kiválasztott zajszint-forgatókönyvekre egymás után
%  lefuttatja a Delayed Observer PINN és a fizika nélküli sima NN tanítását,
%  kiértékeli őket a nem látott tesztprofilon (nyers egyenlet és IIR szűrő
%  mellett), majd minden eredményt elment a 'benchmark_results' mappába.
%
%  HASZNÁLAT:
%    1) Futtasd le egyszer a DCmotor_DataGen_DelayedObserver.m scriptet,
%       hogy a 20 s-os referencia .mat biztosan friss legyen.
%    2) Lent az "1. BEÁLLÍTÁSOK" részben kapcsold be/ki (enabled = true/false)
%       a futtatni kívánt forgatókönyveket, vagy írd át a paramétereket.
%    3) Indítsd el ezt a scriptet. Minden forgatókönyv után azonnal ment
%       .mat fájlt, így ha később megszakítod, a kész futások megmaradnak.
%  ========================================================================

clear;
clc;
close all;

%% 1. BEÁLLÍTÁSOK (ITT TUDOD EGYSZERŰEN ÁLLÍTANI A MÉRÉSEKET)

% --- Közös tanítási hiperparaméterek ---
numAdamIterations = 20000;  % Adam iterációk száma (PINN és sima NN is)
lambdaPhysics     = 5;      % Fizika loss súlya
lambdaData        = 20;     % Adat loss súlya
randomSeed        = 42;     % Fix seed: minden forgatókönyv reprodukálható

% --- Kimeneti mappa az elmentett .mat fájloknak ---
outputFolder = "benchmark_results";

% --- Forgatókönyvek listája ---
% Mezők jelentése:
%   enabled          : true = lefuttatja, false = kihagyja
%   name             : fájlnévhez használt rövid azonosító (ékezet/szóköz nélkül)
%   label            : szép név a kiíráshoz / táblázathoz
%   trainInputNoise  : tanító TDL bemenet szenzorzaja (sigma)
%   trainTargetNoise : tanító céladat (és loadEq címke) zaja (sigma)
%   testNoise        : éles tesztprofil szenzorzaja (sigma)
%   useLoadInPinn    : false = tiszta PINN (2 csatornás data loss: i, omega)
%                      true  = PINN + loadEq (3 csatornás data loss: i, omega, loadEq)
%   tauFilter        : elsődleges IIR szűrő időállandó [s] az összehasonlításhoz

scenarios = [ ...
    struct( ...
        'enabled',          true, ...
        'name',             "scen1_nominal", ...
        'label',            "1. Nominális (0.01 / 0.01 -> 0.01, PINN loadEq nélkül)", ...
        'trainInputNoise',  0.01, ...
        'trainTargetNoise', 0.01, ...
        'testNoise',        0.01, ...
        'useLoadInPinn',    false, ...
        'tauFilter',        0.03), ...
    struct( ...
        'enabled',          true, ...
        'name',             "scen2_mismatch_low_to_high", ...
        'label',            "2. Kis zajú labor -> zajos üzem (0.001 / 0.001 -> 0.05)", ...
        'trainInputNoise',  0.001, ...
        'trainTargetNoise', 0.001, ...
        'testNoise',        0.05, ...
        'useLoadInPinn',    false, ...
        'tauFilter',        0.09), ...
    struct( ...
        'enabled',          true, ...
        'name',             "scen3_denoising_pinn_only", ...
        'label',            "3. Próbapadi denoising - tiszta PINN (0.05 / 0.001 -> 0.05)", ...
        'trainInputNoise',  0.05, ...
        'trainTargetNoise', 0.001, ...
        'testNoise',        0.05, ...
        'useLoadInPinn',    false, ...
        'tauFilter',        0.09), ...
    struct( ...
        'enabled',          true, ...
        'name',             "scen4_denoising_pinn_loadEq", ...
        'label',            "4. Próbapadi denoising - PINN + loadEq (0.05 / 0.001 -> 0.05)", ...
        'trainInputNoise',  0.05, ...
        'trainTargetNoise', 0.001, ...
        'testNoise',        0.05, ...
        'useLoadInPinn',    true, ...
        'tauFilter',        0.09), ...
    struct( ...
        'enabled',          false, ... % Opcionális: állítsd true-ra, ha ezt is akarod!
        'name',             "scen5_clean_to_noisy", ...
        'label',            "5. Zajmentes -> zajos (0.00 / 0.00 -> 0.01)", ...
        'trainInputNoise',  0.00, ...
        'trainTargetNoise', 0.00, ...
        'testNoise',        0.01, ...
        'useLoadInPinn',    false, ...
        'tauFilter',        0.03) ...
];


%% 2. REFERENCIA ADATOK ÉS TESZTPROFIT ELŐKÉSZÍTÉSE

if ~isfile("DCmotor_ODE45_reference_DelayedObserver.mat")
    error("Hiányzik a DCmotor_ODE45_reference_DelayedObserver.mat! Futtasd előbb a DCmotor_DataGen_DelayedObserver.m scriptet.");
end

odeRef = load("DCmotor_ODE45_reference_DelayedObserver.mat");
dt = odeRef.t(2) - odeRef.t(1);
fprintf("Betöltött tanító referencia: T = %.2f s (%d minta, dt = %.4f s)\n", ...
    odeRef.t(end), length(odeRef.t), dt);

if odeRef.t(end) < 19.5
    warning("A betöltött referencia nem 20 s hosszú (T = %.2f s). Ha a 20 s-os profilt akarod, futtasd előbb a DCmotor_DataGen_DelayedObserver.m scriptet!", odeRef.t(end));
end

if ~isfolder(outputFolder)
    mkdir(outputFolder);
end

% Nem látott tesztprofil generálása (ugyanaz minden forgatókönyvben)
U_test = @(t) 5 * (t < 3.0) + 10 * (t >= 3.0 & t < 7.0) + 7 * (t >= 7.0);
load_torque_test = @(t) 0 * (t < 1.5) + 0.05 * (t >= 1.5 & t < 4.5) + 0.12 * (t >= 4.5 & t < 8.0) + 0 * (t >= 8.0);

eqTest = @(t, y) [(U_test(t) - odeRef.R*y(1) - odeRef.Ke*y(2))/odeRef.L;
                  (odeRef.Kt*y(1) - odeRef.b*y(2) - load_torque_test(t))/odeRef.J;
                  y(2)];

tTestGrid = (0:dt:10)';
[tTest, yTest] = ode45(eqTest, tTestGrid, [0; 0; 0]);
UTest = U_test(tTest)';
loadTest = load_torque_test(tTest);

% Lépcsőkörnyéki (+/- 0.10 s) és plató maszkok a kiértékeléshez
stepMask    = abs(tTest - 1.5) <= 0.10 | abs(tTest - 4.5) <= 0.10 | abs(tTest - 8.0) <= 0.10;
plateauMask = ~stepMask;

calcRMSE = @(est, ref) sqrt(mean((est - ref).^2));


%% 3. FORGATÓKÖNYVEK FUTTATÁSA

summaryRows = {};
enabledIdx = find([scenarios.enabled]);
fprintf("\nÖsszesen %d engedélyezett forgatókönyv fog lefutni.\n\n", numel(enabledIdx));

for runPos = 1:numel(enabledIdx)
    sc = scenarios(enabledIdx(runPos));

    fprintf("=================================================================================\n");
    fprintf("[%d/%d] %s\n", runPos, numel(enabledIdx), sc.label);
    fprintf("=================================================================================\n");

    % Fix seed minden forgatókönyv elején -> reprodukálható zaj és kezdősúlyok
    rng(randomSeed);

    % --- 3.1 Zajos tanító adatok ---
    iMeasInput     = odeRef.y(:, 1)' + sc.trainInputNoise * randn(size(odeRef.y(:, 1)'));
    omegaMeasInput = odeRef.y(:, 2)' + sc.trainInputNoise * randn(size(odeRef.y(:, 2)'));

    if sc.trainTargetNoise == sc.trainInputNoise
        iMeasTarget     = iMeasInput;
        omegaMeasTarget = omegaMeasInput;
    else
        iMeasTarget     = odeRef.y(:, 1)' + sc.trainTargetNoise * randn(size(odeRef.y(:, 1)'));
        omegaMeasTarget = odeRef.y(:, 2)' + sc.trainTargetNoise * randn(size(odeRef.y(:, 2)'));
    end
    U = odeRef.U';

    % Nyers egyenletből számolt terhelés a tanító adatsoron
    dOmegaMeas = (omegaMeasTarget - [0, omegaMeasTarget(1:end-1)]) / dt;
    loadEqTrain = (odeRef.Kt * iMeasTarget - odeRef.b * omegaMeasTarget - odeRef.J * dOmegaMeas)';

    % 12 késleltetéses (37 elemű) TDL bemenet építése és normalizálása
    xInputRaw = buildTDLInput(U, iMeasInput, omegaMeasInput);
    xScale    = max(abs(xInputRaw), [], 2);
    xInput    = dlarray(xInputRaw ./ xScale, "CB");

    yData2Ch = dlarray([iMeasTarget; omegaMeasTarget], "CB");
    yData3Ch = dlarray([iMeasTarget; omegaMeasTarget; loadEqTrain'], "CB");
    yScaleNN = max(abs(extractdata(yData3Ch)), [], 2);
    uData    = dlarray(U, "CB");

    if sc.useLoadInPinn
        yDataPINN = yData3Ch;
    else
        yDataPINN = yData2Ch;
    end

    % --- 3.2 Közös kezdőhálózat (fair összehasonlítás) ---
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

    % --- 3.3 PINN tanítása ---
    fprintf("  -> 1/2: PINN tanítása (useLoadInPinn = %s)...\n", string(sc.useLoadInPinn));
    netPINN      = netInit;
    avgGradPINN  = [];
    avgSqGradPINN = [];
    lossHistPINN = zeros(numAdamIterations, 3); % [total, physics, data]

    tStart = tic;
    for iter = 1:numAdamIterations
        lr = getLearningRate(iter);

        [loss, gradients, physicsLoss, dataLoss] = dlfeval( ...
            @DCmotor_modelLoss_DelayedObserver, netPINN, xInput, yDataPINN, dt, ...
            odeRef.R, odeRef.L, odeRef.J, odeRef.b, ...
            odeRef.Kt, odeRef.Ke, uData, ...
            lambdaPhysics, lambdaData);

        [netPINN, avgGradPINN, avgSqGradPINN] = adamupdate( ...
            netPINN, gradients, avgGradPINN, avgSqGradPINN, iter, lr);

        lossHistPINN(iter, :) = [extractdata(loss), extractdata(physicsLoss), extractdata(dataLoss)];

        if mod(iter, 5000) == 0 || iter == 1
            fprintf("     PINN Iter %5d | Total: %.5g | Phys: %.5g | Data: %.5g\n", ...
                iter, lossHistPINN(iter, 1), lossHistPINN(iter, 2), lossHistPINN(iter, 3));
        end
    end
    trainTimePINN = toc(tStart);
    fprintf("     PINN tanítási idő: %.2f s\n", trainTimePINN);

    % --- 3.4 Fizika nélküli sima NN tanítása ---
    fprintf("  -> 2/2: Sima NN (fizika nélkül, loadEq címkével) tanítása...\n");
    netNN      = netInit;
    avgGradNN  = [];
    avgSqGradNN = [];
    lossHistNN = zeros(numAdamIterations, 1);

    tStart = tic;
    for iter = 1:numAdamIterations
        lr = getLearningRate(iter);

        [lossNN, gradNN] = dlfeval(@modelLoss_DataOnlyNN, netNN, xInput, yData3Ch, yScaleNN);
        [netNN, avgGradNN, avgSqGradNN] = adamupdate( ...
            netNN, gradNN, avgGradNN, avgSqGradNN, iter, lr);

        lossHistNN(iter) = extractdata(lossNN);

        if mod(iter, 5000) == 0 || iter == 1
            fprintf("     Sima NN Iter %5d | Data Loss: %.5g\n", iter, lossHistNN(iter));
        end
    end
    trainTimeNN = toc(tStart);
    fprintf("     Sima NN tanítási idő: %.2f s\n", trainTimeNN);

    % --- 3.5 Kiértékelés a nem látott tesztprofilon ---
    iMeasTest     = yTest(:, 1)' + sc.testNoise * randn(size(yTest(:, 1)'));
    omegaMeasTest = yTest(:, 2)' + sc.testNoise * randn(size(yTest(:, 2)'));

    xInputTestRaw = buildTDLInput(UTest, iMeasTest, omegaMeasTest);
    xInputTest    = dlarray(xInputTestRaw ./ xScale, "CB");

    % 1) Nyers analitikus egyenlet
    dOmegaMeasTest = (omegaMeasTest - [0, omegaMeasTest(1:end-1)]) / dt;
    loadEqTest = (odeRef.Kt * iMeasTest - odeRef.b * omegaMeasTest - odeRef.J * dOmegaMeasTest)';

    % 2) Elsőrendű IIR szűrő (elsődleges tauFilter + összevetéshez 0.03 és 0.09 is)
    [iSmoothTest, omegaSmoothTest, loadEqFiltTest]       = applyFirstOrderIIR(iMeasTest, omegaMeasTest, dt, sc.tauFilter, odeRef);
    [~, ~, loadEqFiltTau003] = applyFirstOrderIIR(iMeasTest, omegaMeasTest, dt, 0.03, odeRef);
    [~, ~, loadEqFiltTau009] = applyFirstOrderIIR(iMeasTest, omegaMeasTest, dt, 0.09, odeRef);

    % 3) Fizika nélküli sima NN
    yNNTest    = extractdata(predict(netNN, xInputTest))';
    loadNNTest = yNNTest(:, 3);

    % 4) PINN
    yPINNTest    = extractdata(predict(netPINN, xInputTest))';
    loadPINNTest = yPINNTest(:, 3);

    % --- 3.6 Metrikák számítása ---
    metrics = struct();
    metrics.load_raw   = [calcRMSE(loadEqTest, loadTest),     calcRMSE(loadEqTest(plateauMask), loadTest(plateauMask)),     calcRMSE(loadEqTest(stepMask), loadTest(stepMask))];
    metrics.load_iir   = [calcRMSE(loadEqFiltTest, loadTest), calcRMSE(loadEqFiltTest(plateauMask), loadTest(plateauMask)), calcRMSE(loadEqFiltTest(stepMask), loadTest(stepMask))];
    metrics.load_iir03 = [calcRMSE(loadEqFiltTau003, loadTest), calcRMSE(loadEqFiltTau003(plateauMask), loadTest(plateauMask)), calcRMSE(loadEqFiltTau003(stepMask), loadTest(stepMask))];
    metrics.load_iir09 = [calcRMSE(loadEqFiltTau009, loadTest), calcRMSE(loadEqFiltTau009(plateauMask), loadTest(plateauMask)), calcRMSE(loadEqFiltTau009(stepMask), loadTest(stepMask))];
    metrics.load_nn    = [calcRMSE(loadNNTest, loadTest),     calcRMSE(loadNNTest(plateauMask), loadTest(plateauMask)),     calcRMSE(loadNNTest(stepMask), loadTest(stepMask))];
    metrics.load_pinn  = [calcRMSE(loadPINNTest, loadTest),   calcRMSE(loadPINNTest(plateauMask), loadTest(plateauMask)),   calcRMSE(loadPINNTest(stepMask), loadTest(stepMask))];

    % Állapotbecslési (szűrési) RMSE: [i_RMSE, omega_RMSE]
    metrics.state_raw  = [calcRMSE(iMeasTest', yTest(:, 1)),       calcRMSE(omegaMeasTest', yTest(:, 2))];
    metrics.state_iir  = [calcRMSE(iSmoothTest', yTest(:, 1)),     calcRMSE(omegaSmoothTest', yTest(:, 2))];
    metrics.state_nn   = [calcRMSE(yNNTest(:, 1), yTest(:, 1)),    calcRMSE(yNNTest(:, 2), yTest(:, 2))];
    metrics.state_pinn = [calcRMSE(yPINNTest(:, 1), yTest(:, 1)),  calcRMSE(yPINNTest(:, 2), yTest(:, 2))];

    % Eredmények kiírása konzolra
    fprintf("\n  EREDMÉNYEK (%s | tauFilter = %.2f s):\n", sc.name, sc.tauFilter);
    fprintf("  %-26s | %-10s | %-10s | %-10s | %-10s | %-10s\n", ...
        "Módszer", "M_L Telj.", "M_L Plató", "M_L Lépcső", "i RMSE", "w RMSE");
    fprintf("  --------------------------------------------------------------------------------------\n");
    fprintf("  %-26s | %10.6f | %10.6f | %10.6f | %10.6f | %10.6f\n", ...
        "1. Nyers egyenlet", metrics.load_raw(1), metrics.load_raw(2), metrics.load_raw(3), metrics.state_raw(1), metrics.state_raw(2));
    fprintf("  %-26s | %10.6f | %10.6f | %10.6f | %10.6f | %10.6f\n", ...
        sprintf("2. IIR (tau=%.2f s)", sc.tauFilter), metrics.load_iir(1), metrics.load_iir(2), metrics.load_iir(3), metrics.state_iir(1), metrics.state_iir(2));
    fprintf("  %-26s | %10.6f | %10.6f | %10.6f | %10.6f | %10.6f\n", ...
        "3. Sima NN (loadEq)", metrics.load_nn(1), metrics.load_nn(2), metrics.load_nn(3), metrics.state_nn(1), metrics.state_nn(2));
    fprintf("  %-26s | %10.6f | %10.6f | %10.6f | %10.6f | %10.6f\n\n", ...
        "4. PINN", metrics.load_pinn(1), metrics.load_pinn(2), metrics.load_pinn(3), metrics.state_pinn(1), metrics.state_pinn(2));

    % --- 3.7 Mentés külön .mat fájlba ---
    result = struct();
    result.scenario        = sc;
    result.hyperparams     = struct('numAdamIterations', numAdamIterations, ...
                                    'lambdaPhysics', lambdaPhysics, ...
                                    'lambdaData', lambdaData, ...
                                    'randomSeed', randomSeed, ...
                                    'dt', dt, ...
                                    'trainDuration', odeRef.t(end));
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
    result.iSmoothTest     = iSmoothTest;
    result.omegaSmoothTest = omegaSmoothTest;
    result.loadEqTest      = loadEqTest;
    result.loadEqFiltTest  = loadEqFiltTest;
    result.loadEqFiltTau003 = loadEqFiltTau003;
    result.loadEqFiltTau009 = loadEqFiltTau009;
    result.yNNTest         = yNNTest;
    result.yPINNTest       = yPINNTest;
    result.metrics         = metrics;

    outFile = fullfile(outputFolder, sc.name + ".mat");
    save(outFile, "result");
    fprintf("  Elmentve: %s\n\n", outFile);

    summaryRows(end+1, :) = { ...
        char(sc.name), sc.trainInputNoise, sc.trainTargetNoise, sc.testNoise, sc.useLoadInPinn, sc.tauFilter, ...
        metrics.load_raw(1), metrics.load_iir(1), metrics.load_nn(1), metrics.load_pinn(1), ...
        metrics.load_iir(2), metrics.load_nn(2), metrics.load_pinn(2), ...
        metrics.load_iir(3), metrics.load_nn(3), metrics.load_pinn(3), ...
        metrics.state_nn(1), metrics.state_pinn(1), metrics.state_nn(2), metrics.state_pinn(2), ...
        trainTimeNN, trainTimePINN ...
    }; %#ok<SAGROW>
end


%% 4. ÖSSZESÍTŐ TÁBLÁZAT MENTÉSE ÉS KIÍRÁSA

if ~isempty(summaryRows)
    summaryTable = cell2table(summaryRows, 'VariableNames', { ...
        'Scenario', 'TrainInNoise', 'TrainTgtNoise', 'TestNoise', 'UseLoadInPinn', 'TauFilter', ...
        'LoadAll_Raw', 'LoadAll_IIR', 'LoadAll_NN', 'LoadAll_PINN', ...
        'LoadPlat_IIR', 'LoadPlat_NN', 'LoadPlat_PINN', ...
        'LoadStep_IIR', 'LoadStep_NN', 'LoadStep_PINN', ...
        'iRMSE_NN', 'iRMSE_PINN', 'wRMSE_NN', 'wRMSE_PINN', ...
        'TimeNN_s', 'TimePINN_s'});

    disp("=== ÖSSZESÍTŐ TÁBLÁZAT ===");
    disp(summaryTable);

    save(fullfile(outputFolder, "all_scenarios_summary.mat"), "summaryTable");
    writetable(summaryTable, fullfile(outputFolder, "all_scenarios_summary.csv"));
    fprintf("Összesítő mentve ide: %s\n", fullfile(outputFolder, "all_scenarios_summary.csv"));
end

disp("Minden kiválasztott benchmark sikeresen lefutott!");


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
    % 12 lépéses kauzális TDL bemenet (37 sor):
    %   U[k ... k-12], i[k-1 ... k-12], omega[k-1 ... k-12]
    N = numel(U);
    xInput = zeros(37, N);
    xInput(1, :) = U;
    for d = 1:12
        xInput(1 + d, :)  = [U(1) * ones(1, d), U(1:end-d)];
        xInput(13 + d, :) = [zeros(1, d),       iSig(1:end-d)];
        xInput(25 + d, :) = [zeros(1, d),       omegaSig(1:end-d)];
    end
end

function [iSmooth, omegaSmooth, loadEqFilt] = applyFirstOrderIIR(iMeas, omegaMeas, dt, tauFilter, odeRef)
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
    dOmegaSmooth = (omegaSmooth - [0, omegaSmooth(1:end-1)]) / dt;
    loadEqFilt   = (odeRef.Kt * iSmooth - odeRef.b * omegaSmooth - odeRef.J * dOmegaSmooth)';
end

function [loss, gradients] = modelLoss_DataOnlyNN(net, xInput, yDataNN, yScaleNN)
    x = forward(net, xInput);
    loss = mean(((x - yDataNN) ./ yScaleNN).^2, "all");
    gradients = dlgradient(loss, net.Learnables);
end
