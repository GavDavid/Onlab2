clear;
clc;
clf;
close all;

R = 2.0; % armature resistance [ohms]
L = 0.5; % armature inductance [H]
J = 0.02; % rotor inertia [kg*m^2]
b = 0.2; % viscous friction coefficient [Nm*s]
Kt = 0.1; % motor torque constant [Nm/A]
Ke = 0.1; % back EMF constant [Vs/rad]

y0 = [0; 0; 0]; % initial state: [current; angular velocity; angular position]
dt = 0.01;
t = (0:dt:20)'; % 20 s, 2001 minta (azonos dt = 0.01 s mintavétel)

% Gazdagabb tanítóprofil (3 szakasz, széles (U, M_L) munkapont-lefedéssel):
%   1) 0 - 12 s: többszintű, aszinkron lépcsők (U: 3.5-13 V, M_L: 0-0.22 Nm)
%   2) 12 - 16 s: folyamatos rámpa + szinuszos gerjesztés (köztes munkapontok, sima tranziensek)
%   3) 16 - 20 s: gyorsabb kombinált / közeli lépcsők (kis és nagy ugrások, 0-ra visszaesés)

tU_steps = [0, 1.2, 2.5, 3.8, 5.0, 6.2, 7.4, 8.6, 9.8, 11.0, 12.0, ...
            16.0, 16.8, 17.6, 18.4, 19.2, 20.1];
U_levels = [6.0, 12.0, 8.0, 4.0, 11.0, 5.0, 13.0, 7.0, 9.5, 3.5, 6.0, ...
            10.5, 4.5, 12.5, 6.5, 9.0, 9.0];

tM_steps = [0, 0.7, 1.8, 2.9, 3.5, 4.4, 5.4, 6.6, 7.1, 8.0, 9.1, 10.3, 11.2, 12.0, ...
            16.0, 16.5, 17.2, 18.0, 18.8, 19.4, 20.1];
M_levels = [0.00, 0.08, 0.18, 0.04, 0.12, 0.02, 0.22, 0.06, 0.16, 0.20, 0.10, 0.03, 0.14, 0.00, ...
            0.05, 0.19, 0.09, 0.15, 0.00, 0.11, 0.11];

U = @(tau) (tau < 12.0 | tau >= 16.0) .* interp1(tU_steps, U_levels, tau, 'previous', 'extrap') + ...
           (tau >= 12.0 & tau < 16.0) .* (8.0 + 3.5 * sin(2*pi*0.35*(tau - 12.0)) + 0.5 * (tau - 14.0));

load_torque = @(tau) (tau < 12.0 | tau >= 16.0) .* interp1(tM_steps, M_levels, tau, 'previous', 'extrap') + ...
                     (tau >= 12.0 & tau < 16.0) .* (0.10 + 0.08 * sin(2*pi*0.55*(tau - 12.0) + 0.7) + 0.015 * (tau - 12.0));

% State equations
eq = @(tau, y) [(U(tau) - R*y(1) - Ke*y(2))/L;
                (Kt*y(1) - b*y(2) - load_torque(tau))/J;
                y(2)];

opts = odeset('MaxStep', 0.005);
[t, y] = ode45(eq, t, y0, opts);

U = U(t);
load_torque = load_torque(t);

save('DCmotor_ODE45_reference_DelayedObserver.mat', 't', 'y', 'R', 'L', 'J', 'b', 'Kt', 'Ke', 'U', 'load_torque');


figure;

subplot(4,1,1)
plot(t, y(:,1))
ylabel('Áram [A]')
grid on

subplot(4,1,2)
plot(t, y(:,2))
ylabel('Szögsebesség [rad/s]')
grid on

subplot(4,1,3)
plot(t, U, 'LineWidth', 1.5)
ylabel('Feszültség [V]')
grid on

subplot(4,1,4)
plot(t, load_torque, 'LineWidth', 1.5)
xlabel('Idő [s]')
ylabel('Terhelés [Nm]')
grid on
