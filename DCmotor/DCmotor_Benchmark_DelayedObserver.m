clear;
clc;
clf;
close all;

rng(42);

%% 1. Adatok betöltése és zajos mérések generálása
odeRef = load("DCmotor_ODE45_reference_DelayedObserver.mat");
dt = odeRef.t(2) - odeRef.t(1);

% Zajszint forgatókönyvek:
%   1) Nominális:                TrainInput = 0.01,  TrainTarget = 0.01,  Test = 0.01
%   2) Zajmentes -> zajos:       TrainInput = 0.00,  TrainTarget = 0.00,  Test = 0.01
%   3) Zajos -> zajosabb:        TrainInput = 0.01,  TrainTarget = 0.01,  Test = 0.05
%   4) Kis zajú labor -> éles:   TrainInput = 0.001, TrainTarget = 0.001, Test = 0.05
%   5) Próbapadi denoising:      TrainInput = 0.05,  TrainTarget = 0.001, Test = 0.05
noiseLevelTrainInput  = 0.05;  % tanító bemenet (TDL) szenzorzaja
noiseLevelTrainTarget = 0.001; % tanító céladat (és loadEq címke) zaja
noiseLevelTest        = 0.05;  % éles teszt szenzorzaja
useLoadInPinnDataLoss = true;  % true: a PINN data loss-ában is szerepel a loadEq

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

% Nyers egyenlet alapú terhelés a tanító adatsoron (a fizika nélküli NN tanításához)
dOmegaMeas = (omegaMeasTarget - [0, omegaMeasTarget(1:end-1)]) / dt;
loadEq = (odeRef.Kt * iMeasTarget - odeRef.b * omegaMeasTarget - odeRef.J * dOmegaMeas)';

% Késleltetett bemenet (k-adik mérés kihagyva, 12 késleltetés)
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
yData = dlarray([iMeasTarget; omegaMeasTarget], "CB");
uData = dlarray(U, "CB");

% Céladat a fizika nélküli NN-nek (iMeasTarget, omegaMeasTarget ÉS a mérésekből számolt loadEq)
yDataNN = dlarray([iMeasTarget; omegaMeasTarget; loadEq'], "CB");
yScaleNN = max(abs(extractdata(yDataNN)), [], 2);

if useLoadInPinnDataLoss
    yDataPINN = yDataNN;
else
    yDataPINN = yData;
end


%% 2. Közös kezdeti hálózat (azonos kezdősúlyok a fair összehasonlításhoz)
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

numAdamIterations = 20000;
learningRate = 1e-3;


%% 3. PINN tanítása (Data Loss + Physics Loss)
if useLoadInPinnDataLoss
    fprintf("=== 1/2: PINN (DelayedObserver, loadEq a data loss-ban) tanítása ===\n");
else
    fprintf("=== 1/2: PINN (DelayedObserver, loadEq NÉLKÜL) tanítása ===\n");
end
netPINN = netInit;
lambdaPhysics = 5;
lambdaData = 20;
avgGradPINN = [];
avgSqGradPINN = [];

tic;
for iter = 1:numAdamIterations
    if iter <= 10000
        learningRate = 1e-3;
    elseif iter <= 15000
        learningRate = 3e-4;
    else
        learningRate = 1e-4;
    end

    [loss, gradients, physicsLoss, dataLoss] = dlfeval(...
        @DCmotor_modelLoss_DelayedObserver, netPINN, xInput, yDataPINN, dt,...
        odeRef.R, odeRef.L, odeRef.J, odeRef.b,...
        odeRef.Kt, odeRef.Ke, uData,...
        lambdaPhysics, lambdaData);

    [netPINN, avgGradPINN, avgSqGradPINN] = adamupdate(netPINN, gradients, avgGradPINN, avgSqGradPINN, iter, learningRate);

    if mod(iter, 2000) == 0 || iter == 1
        fprintf("PINN Iter %5d | Total: %.5g | Phys: %.5g | Data: %.5g\n", ...
            iter, extractdata(loss), extractdata(physicsLoss), extractdata(dataLoss));
    end
end
fprintf("PINN tanítási idő: %.2f s\n\n", toc);


%% 4. Fizika nélküli sima NN tanítása (Physics Loss = 0, loadEq a Data Loss-ban)
fprintf("=== 2/2: Sima NN (fizika nélkül, loadEq címkével) tanítása ===\n");
netNN = netInit;
avgGradNN = [];
avgSqGradNN = [];

tic;
for iter = 1:numAdamIterations
    if iter <= 10000
        learningRate = 1e-3;
    elseif iter <= 15000
        learningRate = 3e-4;
    else
        learningRate = 1e-4;
    end

    [lossNN, gradNN] = dlfeval(@modelLoss_DataOnlyNN, netNN, xInput, yDataNN, yScaleNN);
    [netNN, avgGradNN, avgSqGradNN] = adamupdate(netNN, gradNN, avgGradNN, avgSqGradNN, iter, learningRate);

    if mod(iter, 2000) == 0 || iter == 1
        fprintf("Sima NN Iter %5d | Data Loss: %.5g\n", iter, extractdata(lossNN));
    end
end
fprintf("Sima NN tanítási idő: %.2f s\n\n", toc);


%% 5. Tesztelés nem látott feszültség- és terhelésprofilon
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

% --- Módszer 1: Nyers analitikus egyenlet (1 lépéses véges differencia) ---
dOmegaMeasTest = (omegaMeasTest - [0, omegaMeasTest(1:end-1)]) / dt;
loadEqTest = (odeRef.Kt * iMeasTest - odeRef.b * omegaMeasTest - odeRef.J * dOmegaMeasTest)';

% --- Módszer 2: Elsőrendű IIR aluláteresztő szűrő + egyenlet ---
tauFilter = 0.09; % szűrő időállandó [s]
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

% --- Módszer 3: Fizika nélküli sima NN (loadEq-ra tanítva) ---
yNNTest = extractdata(predict(netNN, xInputTest))';
loadNNTest = yNNTest(:, 3);

% --- Módszer 4: Tiszta PINN (DelayedObserver) ---
yPINNTest = extractdata(predict(netPINN, xInputTest))';
loadPINNTest = yPINNTest(:, 3);


%% 6. Kiértékelés (Teljes, Plató és Lépcső-környéki RMSE a tesztprofilon)
% Terhelésugrások környezete (1.5 s, 4.5 s, 8.0 s +/- 0.10 s) vs. konstans platók
stepMask = abs(tTest - 1.5) <= 0.10 | abs(tTest - 4.5) <= 0.10 | abs(tTest - 8.0) <= 0.10;
plateauMask = ~stepMask;

calcRMSE = @(est, ref) sqrt(mean((est - ref).^2));

if useLoadInPinnDataLoss
    pinnLabel = '4. PINN (DelayedObserver + loadEq)';
else
    pinnLabel = '4. PINN (DelayedObserver)';
end

methods = {
    '1. Nyers egyenlet (loadEq)',          loadEqTest;
    '2. Szűrt egyenlet (IIR szűrő)',       loadEqFiltTest;
    '3. Sima NN (fizika nélkül, loadEq)',  loadNNTest;
    pinnLabel,                             loadPINNTest
};

fprintf('=================================================================================\n');
fprintf(' TERHELŐNYOMATÉK BECSLÉS ÖSSZEHASONLÍTÁS (TESZT PROFIL)\n');
fprintf(' Tanítási zaj (bemenet / cél): %.4f / %.4f | Teszt zaj: %.4f\n', ...
    noiseLevelTrainInput, noiseLevelTrainTarget, noiseLevelTest);
fprintf('=================================================================================\n');
fprintf('%-36s | %-12s | %-12s | %-12s\n', 'Módszer', 'Teljes [Nm]', 'Plató [Nm]', 'Lépcső [Nm]');
fprintf('---------------------------------------------------------------------------------\n');
for m = 1:size(methods, 1)
    est = methods{m, 2};
    rmseAll     = calcRMSE(est, loadTest);
    rmsePlateau = calcRMSE(est(plateauMask), loadTest(plateauMask));
    rmseStep    = calcRMSE(est(stepMask), loadTest(stepMask));
    fprintf('%-36s | %12.6f | %12.6f | %12.6f\n', methods{m, 1}, rmseAll, rmsePlateau, rmseStep);
end
fprintf('=================================================================================\n');


%% 7. Ábrázolás
figure('Name', 'Terhelésbecslés Benchmark - Teszt profil');

subplot(3, 1, 1)
plot(tTest, loadEqTest, 'g-', tTest, loadTest, 'b-', tTest, loadPINNTest, 'r--', 'LineWidth', 1.1)
title('1. Nyers egyenlet vs. PINN (Teszt profil)')
ylabel('Terhelés [Nm]')
ylim([-0.08, 0.22])
legend('Nyers egyenlet', 'ODE45 (igaz)', 'PINN')
grid on

subplot(3, 1, 2)
plot(tTest, loadEqFiltTest, 'm-', tTest, loadTest, 'b-', tTest, loadPINNTest, 'r--', 'LineWidth', 1.2)
title('2. Elsőrendű IIR szűrt egyenlet vs. PINN')
ylabel('Terhelés [Nm]')
ylim([-0.08, 0.22])
legend('Szűrt egyenlet (IIR)', 'ODE45 (igaz)', 'PINN')
grid on

subplot(3, 1, 3)
plot(tTest, loadNNTest, 'c-', tTest, loadTest, 'b-', tTest, loadPINNTest, 'r--', 'LineWidth', 1.2)
title('3. Sima NN (fizika nélkül, loadEq a data loss-ban) vs. PINN')
xlabel('Idő [s]')
ylabel('Terhelés [Nm]')
ylim([-0.08, 0.22])
legend('Sima NN (fizika nélkül)', 'ODE45 (igaz)', 'PINN')
grid on


% Kinagyított lépcső (t = 4.5 s környéke: 0.05 Nm -> 0.12 Nm ugrás)
figure('Name', 'Kinagyított terhelésugrás (t = 4.5 s)');
zoomMask = tTest >= 4.2 & tTest <= 4.9;
plot(tTest(zoomMask), loadTest(zoomMask), 'b-', 'LineWidth', 2.0); hold on;
plot(tTest(zoomMask), loadEqTest(zoomMask), 'g-', 'LineWidth', 0.8);
plot(tTest(zoomMask), loadEqFiltTest(zoomMask), 'm-', 'LineWidth', 1.5);
plot(tTest(zoomMask), loadNNTest(zoomMask), 'c-', 'LineWidth', 1.2);
plot(tTest(zoomMask), loadPINNTest(zoomMask), 'r--', 'LineWidth', 1.8);
xlabel('Idő [s]')
ylabel('Terhelés [Nm]')
title('Terhelésugrás követése kinagyítva (t = 4.5 s)')
legend('ODE45 (igaz)', 'Nyers egyenlet', 'Szűrt egyenlet (IIR)', 'Sima NN (fizika nélkül)', 'PINN', 'Location', 'best')
grid on

disp("Benchmark lefutott :)");


%% Segédfüggvény a fizika nélküli sima NN veszteségéhez
function [loss, gradients] = modelLoss_DataOnlyNN(net, xInput, yDataNN, yScaleNN)
    x = forward(net, xInput);
    loss = mean(((x - yDataNN) ./ yScaleNN).^2, "all");
    [gradients] = dlgradient(loss, net.Learnables);
end
