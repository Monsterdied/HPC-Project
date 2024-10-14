FROM ubuntu:latest

LABEL name="ubuntu-dev"
MAINTAINER "Jonas Schuhmacher"

RUN apt update
RUN apt install build-essential cmake ninja-build gdb libomp-dev libopenmpi-dev git -y