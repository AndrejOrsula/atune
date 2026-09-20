#!/bin/sh
# A thermostat, with nothing in it that knows about atune.
#
# Simulates four hours of a heated room, one minute per step, and prints one
# number on its last line of stdout: the mean squared error against the 21 degree
# setpoint, in degrees squared. Lower is better. The two gains of the controller
# are its only settings, and it exits 2 on an argument it does not recognise.
#
#   ./thermostat.sh --kp=0.18 --ki=0.0064

set -eu

# The objective is a machine-readable number, regardless of the caller's locale.
export LC_ALL=C

kp=1.0
ki=0.0
for arg in "$@"; do
    case ${arg} in
        --kp=*) kp=${arg#--kp=} ;;
        --ki=*) ki=${arg#--ki=} ;;
        *)
            echo "thermostat: unknown argument: ${arg}" >&2
            exit 2
            ;;
    esac
done

awk -v kp="${kp}" -v ki="${ki}" '
BEGIN {
    setpoint = 21     # degrees the room should hold
    outside  = 5      # degrees outside
    leak     = 0.02   # fraction of the indoor-outdoor gap lost per minute
    power    = 1.0    # degrees per minute at full heat
    lag      = 0.25   # how quickly the radiator reaches the commanded power
    delay    = 5      # minutes before the sensor across the room sees a change

    room = setpoint                             # start held at the setpoint,
    radiator = leak * (setpoint - outside) / power   # radiator already balancing
    for (i = 0; i <= delay; i++) sensor[i] = setpoint
    integral = 0
    error_sq = 0

    for (minute = 0; minute < 240; minute++) {
        window = (minute >= 60 && minute < 120) ? 2 : 1   # an hour of open window
        error = setpoint - sensor[minute % (delay + 1)]   # what the sensor saw
        integral += error
        heat = kp * error + ki * integral
        if (heat < 0) heat = 0    # a heater cannot cool,
        if (heat > 1) heat = 1    # nor exceed its rating
        radiator += lag * (heat - radiator)
        room += power * radiator - window * leak * (room - outside)
        sensor[minute % (delay + 1)] = room
        error_sq += (setpoint - room) * (setpoint - room)
    }
    printf "%.6f\n", error_sq / 240
}'
