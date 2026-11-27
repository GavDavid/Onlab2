function [loss, gradNet, gradFric, physicsLoss, dataLoss] = ...
    DCmotor_modelLoss_NonlinearFriction(net, netFric, xInput, yData, unloadedIdx, dt,...
    R, L, J, Kt, Ke, U,...
    lambdaPhysics, lambdaData)

    %% Prediction and Derivatives
    x = forward(net, xInput);
    dxdt = (x(:, 2:end) - x(:, 1:end-1)) / dt;
     
    %% Physics loss
    iPred = 0.5 * (x(1, 2:end) + x(1, 1:end-1));
    omegaPred = 0.5 * (x(2, 2:end) + x(2, 1:end-1));
    loadTorquePred = x(3, 2:end);
    uMid = 0.5 * (U(:, 2:end) + U(:, 1:end-1));

    U_scale = max(abs(extractdata(U)));
    M_scale = Kt * max(abs(extractdata(yData(1, :))));
    y_scale = max(abs(extractdata(yData)), [], 2);

    fricPred = forward(netFric, omegaPred / y_scale(2));

    resI = (L * dxdt(1, :) - (uMid - R * iPred - Ke * omegaPred)) / U_scale;
    resOmega = (J * dxdt(2, :) - (Kt * iPred - fricPred - loadTorquePred)) / M_scale;

    physicsLoss = mean(resI.^2 + resOmega.^2);
    
    %% Data loss
    stateLoss = mean(((x(1:2, :) - yData) ./ y_scale).^2, "all");
    unloadedLoss = mean((x(3, unloadedIdx) / M_scale).^2, "all");
    dataLoss = stateLoss + unloadedLoss;

    %% Total Loss
    loss = lambdaPhysics * physicsLoss + lambdaData * dataLoss;
    
    %% Gradients
    [gradNet, gradFric] = dlgradient(loss, net.Learnables, netFric.Learnables);
end
