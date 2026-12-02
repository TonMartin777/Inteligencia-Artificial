#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Created on Thu Sep  8 11:22:03 2022

@author: ignasi
"""
import copy
import math

import chess
import board
import numpy as np
import sys
import queue
from typing import List

RawStateType = List[List[List[int]]]

from itertools import permutations
import random

class Aichess():
    """
    A class to represent the game of chess.

    ...

    Attributes:
    -----------
    chess : Chess
        represents the chess game
        
    listNextStates : list
        List of next possible states for the current player.

    listVisitedStates : list
        List of all visited states during A* and other search algorithms.

    listVisitedSituations : list
        List of visited game situations (state + color) for minimax/alpha-beta pruning.

    pathToTarget : list
        Sequence of states from the initial state to the target (used by A*).

    depthMax : int
        Maximum search depth for minimax/alpha-beta searches.

    dictPath : dict
        Dictionary used to reconstruct the path in A* search.

    Methods:
    --------
    copyState(state) -> list
        Returns a deep copy of the given state.

    isVisitedSituation(color, mystate) -> bool
        Checks whether a given state with a specific color has already been visited.

    getListNextStatesW(myState) -> list
        Returns a list of possible next states for the white pieces.

    getListNextStatesB(myState) -> list
        Returns a list of possible next states for the black pieces.

    isSameState(a, b) -> bool
        Checks whether two states represent the same board configuration.

    isVisited(mystate) -> bool
        Checks if a given state has been visited in search algorithms.

    getCurrentState() -> list
        Returns the combined state of both white and black pieces.

    getNextPositions(state) -> list
        Returns a list of possible next positions for a given state.

    heuristica(currentState, color) -> int
        Calculates a heuristic value for the current state from the perspective of the given color.

    movePieces(start, depthStart, to, depthTo) -> None
        Moves all pieces along the path between two states.

    changeState(start, to) -> None
        Moves a single piece from start state to to state.

    reconstructPath(state, depth) -> None
        Reconstructs the path from initial state to the target state for A*.

    isWatchedWk(currentState) / isWatchedBk(currentState) -> bool
        Checks if the white or black king is under threat.

    allWkMovementsWatched(currentState) / allBkMovementsWatched(currentState) -> bool
        Checks if all moves of the white or black king are under threat.

    isWhiteInCheckMate(currentState) / isBlackInCheckMate(currentState) -> bool
        Determines if the white or black king is in checkmate.

    minimaxGame(depthWhite: int, depthBlack: int) -> To be implemented by you
        Simulates a full game using the Minimax algorithm for both white and black.

    alphaBetaPoda(depthWhite: int, depthBlack: int) -> To be implemented by you
        Simulates a game where both players use Minimax with Alpha-Beta Pruning.

    expectimax(depthWhite: int, depthBlack: int) -> To be implemented by you
        Simulates a full game where both players use the Expectimax algorithm.

    mean(values: list[float]) -> float
        Returns the arithmetic mean (average) of a list of numerical values.

    standardDeviation(values: list[float], mean_value: float) -> float
        Computes the standard deviation of a list of numerical values based on the given mean.

    calculateValue(values: list[float]) -> float
        Computes the expected value from a set of scores using soft-probabilities 
        derived from normalized values (exponential weighting). Can be useful for Expectimax.

    """

    def __init__(self, TA, myinit=True):

        if myinit:
            self.chess = chess.Chess(TA, True)
        else:
            self.chess = chess.Chess([], False)

        self.listNextStates = []
        self.listVisitedStates = []
        self.listVisitedSituations = []
        self.pathToTarget = []
        self.depthMax = 8;
        # Dictionary to reconstruct the visited path
        self.dictPath = {}
        # Prepare a dictionary to control the visited state and at which
        # depth they were found for DepthFirstSearchOptimized
        self.dictVisitedStates = {}
        self.FINAL_STATES = self.get_checkmate_states()

    def copyState(self, state):
        
        copyState = []
        for piece in state:
            copyState.append(piece.copy())
        return copyState
        
    def isVisitedSituation(self, color, mystate):
        
        if (len(self.listVisitedSituations) > 0):
            perm_state = list(permutations(mystate))

            isVisited = False
            for j in range(len(perm_state)):

                for k in range(len(self.listVisitedSituations)):
                    if self.isSameState(list(perm_state[j]), self.listVisitedSituations.__getitem__(k)[1]) and color == \
                            self.listVisitedSituations.__getitem__(k)[0]:
                        isVisited = True

            return isVisited
        else:
            return False

    def getListNextStatesW(self, myState):

        self.chess.boardSim.getListNextStatesW(myState)
        self.listNextStates = self.chess.boardSim.listNextStates.copy()

        return self.listNextStates

    def getListNextStatesB(self, myState):
        self.chess.boardSim.getListNextStatesB(myState)
        self.listNextStates = self.chess.boardSim.listNextStates.copy()

        return self.listNextStates

    def isSameState(self, a, b):

        isSameState1 = True
        # a and b are lists
        for k in range(len(a)):

            if a[k] not in b:
                isSameState1 = False

        isSameState2 = True
        # a and b are lists
        for k in range(len(b)):

            if b[k] not in a:
                isSameState2 = False

        isSameState = isSameState1 and isSameState2
        return isSameState

    def isVisited(self, mystate):

        if (len(self.listVisitedStates) > 0):
            perm_state = list(permutations(mystate))

            isVisited = False
            for j in range(len(perm_state)):

                for k in range(len(self.listVisitedStates)):

                    if self.isSameState(list(perm_state[j]), self.listVisitedStates[k]):
                        isVisited = True

            return isVisited
        else:
            return False 

    def newBoardSim(self, listStates):
        # We create a  new boardSim
        TA = np.zeros((8, 8))
        for state in listStates:
            TA[state[0]][state[1]] = state[2]

        self.chess.newBoardSim(TA)

    def getPieceState(self, state, piece):
        pieceState = None
        for i in state:
            if i[2] == piece:
                pieceState = i
                break
        return pieceState

    def getCurrentState(self):
        listStates = []
        for i in self.chess.board.currentStateW:
            listStates.append(i)
        for j in self.chess.board.currentStateB:
            listStates.append(j)
        return listStates

    def getNextPositions(self, state):
        # Given a state, we check the next possible states
        # From these, we return a list with position, i.e., [row, column]
        if state == None:
            return None
        if state[2] > 6:
            nextStates = self.getListNextStatesB([state])
        else:
            nextStates = self.getListNextStatesW([state])
        nextPositions = []
        for i in nextStates:
            nextPositions.append(i[0][0:2])
        return nextPositions

    def getWhiteState(self, currentState):
        whiteState = []
        wkState = self.getPieceState(currentState, 6)
        whiteState.append(wkState)
        wrState = self.getPieceState(currentState, 2)
        if wrState != None:
            whiteState.append(wrState)
        return whiteState

    def getBlackState(self, currentState):
        blackState = []
        bkState = self.getPieceState(currentState, 12)
        blackState.append(bkState)
        brState = self.getPieceState(currentState, 8)
        if brState != None:
            blackState.append(brState)
        return blackState

    def getMovement(self, state, nextState):
        # Given a state and a successor state, return the postiion of the piece that has been moved in both states
        pieceState = None
        pieceNextState = None
        for piece in state:
            if piece not in nextState:
                movedPiece = piece[2]
                pieceNext = self.getPieceState(nextState, movedPiece)
                if pieceNext != None:
                    pieceState = piece
                    pieceNextState = pieceNext
                    break

        return [pieceState, pieceNextState]

    def movePieces(self, start, depthStart, to, depthTo):
        
        # To move from one state to the next we will need to find
        # the state in common, and then move until the node 'to'
        moveList = []
        # We want that the depths are equal to find a common ancestor
        nodeTo = to
        nodeStart = start
        # if the depth of the node To is larger than that of start, 
        # we pick the ancesters of the node until being at the same
        # depth
        while(depthTo > depthStart):
            moveList.insert(0,to)
            nodeTo = self.dictPath[str(nodeTo)][0]
            depthTo-=1
        # Analogous to the previous case, but we trace back the ancestors
        #until the node 'start'
        while(depthStart > depthTo):
            ancestreStart = self.dictPath[str(nodeStart)][0]
            # We move the piece the the parerent state of nodeStart
            self.changeState(nodeStart, ancestreStart)
            nodeStart = ancestreStart
            depthStart -= 1

        moveList.insert(0,nodeTo)
        # We seek for common node
        while nodeStart != nodeTo:
            ancestreStart = self.dictPath[str(nodeStart)][0]
            # Move the piece the the parerent state of nodeStart
            self.changeState(nodeStart,ancestreStart)
            # pick the parent of nodeTo
            nodeTo = self.dictPath[str(nodeTo)][0]
            # store in the list
            moveList.insert(0,nodeTo)
            nodeStart = ancestreStart
        # Move the pieces from the node in common
        # until the node 'to'
        for i in range(len(moveList)):
            if i < len(moveList) - 1:
                self.changeState(moveList[i],moveList[i+1])

    def reconstructPath(self, state, depth):
        # Once the solution is found, reconstruct the path taken to reach it
        for i in range(depth):
            self.pathToTarget.insert(0, state)
            # For each node, retrieve its parent from dictPath
            state = self.dictPath[str(state)][0]

        # Insert the root node at the beginning
        self.pathToTarget.insert(0, state)


    def changeState(self, start, to):
        # Determine which piece has moved from the start state to the next state
        if start[0] == to[0]:
            movedPieceStart = 1
            movedPieceTo = 1
        elif start[0] == to[1]:
            movedPieceStart = 1
            movedPieceTo = 0
        elif start[1] == to[0]:
            movedPieceStart = 0
            movedPieceTo = 1
        else:
            movedPieceStart = 0
            movedPieceTo = 0

        # Move the piece that changed
        self.chess.moveSim(start[movedPieceStart], to[movedPieceTo])     

    def isWatchedBk(self, currentState):

        self.newBoardSim(currentState)

        bkPosition = self.getPieceState(currentState, 12)[0:2]
        wkState = self.getPieceState(currentState, 6)
        wrState = self.getPieceState(currentState, 2)

        # If the white king has been captured, this is not a valid configuration
        if wkState is None:
            return False

        # Check all possible moves of the white king to see if it can capture the black king
        for wkPosition in self.getNextPositions(wkState):
            if bkPosition == wkPosition:
                # Black king would be in check
                return True

        if wrState is not None:
            # Check all possible moves of the white rook to see if it can capture the black king
            for wrPosition in self.getNextPositions(wrState):
                if bkPosition == wrPosition:
                    return True

        return False

    def allBkMovementsWatched(self, currentState):
        # In this method, we check if the black king is threatened by the white pieces

        self.newBoardSim(currentState)
        # Get the current state of the black king
        bkState = self.getPieceState(currentState, 12)
        allWatched = False

        # If the black king is on the edge of the board, all its moves might be under threat
        if bkState[0] == 0 or bkState[0] == 7 or bkState[1] == 0 or bkState[1] == 7:
            wrState = self.getPieceState(currentState, 2)
            whiteState = self.getWhiteState(currentState)
            allWatched = True
            # Get the future states of the black pieces
            nextBStates = self.getListNextStatesB(self.getBlackState(currentState))

            for state in nextBStates:
                newWhiteState = whiteState.copy()
                # Check if the white rook has been captured; if so, remove it from the state
                if wrState is not None and wrState[0:2] == state[0][0:2]:
                    newWhiteState.remove(wrState)
                state = state + newWhiteState
                # Move the black pieces to the new state
                self.newBoardSim(state)

                # Check if in this position the black king is not threatened; 
                # if so, not all its moves are under threat
                if not self.isWatchedBk(state):
                    allWatched = False
                    break

        # Restore the original board state
        self.newBoardSim(currentState)
        return allWatched

    def isBlackInCheckMate(self, currentState):
        if self.isWatchedBk(currentState) and self.allBkMovementsWatched(currentState):
            return True

        return False


    def isWatchedWk(self, currentState):
        self.newBoardSim(currentState)

        wkPosition = self.getPieceState(currentState, 6)[0:2]
        bkState = self.getPieceState(currentState, 12)
        brState = self.getPieceState(currentState, 8)

        # If the black king has been captured, this is not a valid configuration
        if bkState is None:
            return False

        # Check all possible moves for the black king and see if it can capture the white king
        for bkPosition in self.getNextPositions(bkState):
            if wkPosition == bkPosition:
                # White king would be in check
                return True

        if brState is not None:
            # Check all possible moves for the black rook and see if it can capture the white king
            for brPosition in self.getNextPositions(brState):
                if wkPosition == brPosition:
                    return True

        return False

    def allWkMovementsWatched(self, currentState):

        self.newBoardSim(currentState)
        # In this method, we check if the white king is threatened by black pieces
        # Get the current state of the white king
        wkState = self.getPieceState(currentState, 6)
        allWatched = False

        # If the white king is on the edge of the board, it may be more vulnerable
        if wkState[0] == 0 or wkState[0] == 7 or wkState[1] == 0 or wkState[1] == 7:
            # Get the state of the black pieces
            brState = self.getPieceState(currentState, 8)
            blackState = self.getBlackState(currentState)
            allWatched = True

            # Get the possible future states for the white pieces
            nextWStates = self.getListNextStatesW(self.getWhiteState(currentState))
            for state in nextWStates:
                newBlackState = blackState.copy()
                # Check if the black rook has been captured. If so, remove it from the state
                if brState is not None and brState[0:2] == state[0][0:2]:
                    newBlackState.remove(brState)
                state = state + newBlackState
                # Move the white pieces to their new state
                self.newBoardSim(state)
                # Check if the white king is not threatened in this position,
                # which implies that not all of its possible moves are under threat
                if not self.isWatchedWk(state):
                    allWatched = False
                    break

        # Restore the original board state
        self.newBoardSim(currentState)
        return allWatched


    def isWhiteInCheckMate(self, currentState):
        if self.isWatchedWk(currentState) and self.allWkMovementsWatched(currentState):
            return True
        return False
    

    def heuristica(self, currentState, color):
        # This method calculates the heuristic value for the current state.
        # The value is initially computed from White's perspective.
        # If the 'color' parameter indicates Black, the final value is multiplied by -1.

        value = 0

        bkState = self.getPieceState(currentState, 12)  # Black King
        wkState = self.getPieceState(currentState, 6)   # White King
        wrState = self.getPieceState(currentState, 2)   # White Rook
        brState = self.getPieceState(currentState, 8)   # Black Rook

        filaBk, columnaBk = bkState[0], bkState[1]
        filaWk, columnaWk = wkState[0], wkState[1]

        if wrState is not None:
            filaWr, columnaWr = wrState[0], wrState[1]
        if brState is not None:
            filaBr, columnaBr = brState[0], brState[1]

        # If the black rook has been captured
        if brState is None:
            value += 50
            fila = abs(filaBk - filaWk)
            columna = abs(columnaWk - columnaBk)
            distReis = min(fila, columna) + abs(fila - columna)

            if distReis >= 3 and wrState is not None:
                filaR = abs(filaBk - filaWr)
                columnaR = abs(columnaWr - columnaBk)
                value += (min(filaR, columnaR) + abs(filaR - columnaR)) / 10

            # For White: the closer our king is to the opponent’s king, the better.
            # Subtract 7 from the king-to-king distance since 7 is the maximum distance possible on the board.
            value += (7 - distReis)

            # If the black king is against a wall, prioritize pushing him into a corner (ideal for checkmate).
            if bkState[0] in (0, 7) or bkState[1] in (0, 7):
                value += (abs(filaBk - 3.5) + abs(columnaBk - 3.5)) * 10
            # Otherwise, encourage moving the black king closer to the wall.
            else:
                value += (max(abs(filaBk - 3.5), abs(columnaBk - 3.5))) * 10

        # If the white rook has been captured.
        # The logic is similar to the previous section but with reversed (negative) values.
        if wrState is None:
            value -= 50
            fila = abs(filaBk - filaWk)
            columna = abs(columnaWk - columnaBk)
            distReis = min(fila, columna) + abs(fila - columna)

            if distReis >= 3 and brState is not None:
                filaR = abs(filaWk - filaBr)
                columnaR = abs(columnaBr - columnaWk)
                value -= (min(filaR, columnaR) + abs(filaR - columnaR)) / 10

            # For White: being closer to the opposing king is better.
            # Subtract 7 from the distance since that’s the maximum possible distance.
            value += (-7 + distReis)

            # If the white king is against a wall, penalize that position.
            if wkState[0] in (0, 7) or wkState[1] in (0, 7):
                value -= (abs(filaWk - 3.5) + abs(columnaWk - 3.5)) * 10
            # Otherwise, encourage the king to stay away from the wall.
            else:
                value -= (max(abs(filaWk - 3.5), abs(columnaWk - 3.5))) * 10

        # If both rooks are still on the board, evaluate king positioning so the game progresses
        if brState is not None and wrState is not None:
            if bkState[0] in (0, 7) or bkState[1] in (0, 7):
                value += (abs(filaBk - 3.5) + abs(columnaBk - 3.5)) * 2
            else:
                value += (max(abs(filaBk - 3.5), abs(columnaBk - 3.5))) * 2

            if wkState[0] in (0, 7) or wkState[1] in (0, 7):
                value -= (abs(filaWk - 3.5) + abs(columnaWk - 3.5)) * 2
            else:
                value -= (max(abs(filaWk - 3.5), abs(columnaWk - 3.5))) * 2

        # If the black king is in check, reward this state.
        if self.isWatchedBk(currentState):
            value += 20
            if self.allBkMovementsWatched(currentState):
                value += 1000

        # If the white king is in check, penalize this state.
        if self.isWatchedWk(currentState):
            value -= 20
            if self.allWkMovementsWatched(currentState):
                value -= 1000

        # If the current player is Black, invert the heuristic value.
        if not color:
            value *= -1

        return value
    
    def mean(self, values):
        # Calculate the arithmetic mean (average) of a list of numeric values.
        total = 0
        n = len(values)
        
        for i in range(n):
            total += values[i]

        return total / n


    def standard_deviation(self, values, mean_value):
        # Calculate the standard deviation of a list of values.
            total = 0
            n = len(values)

            for i in range(n):
                total += pow(values[i] - mean_value, 2)

            return pow(total / n, 1 / 2)


    def calculateValue(self, values):
        # Calculate a weighted expected value based on normalized probabilities. - useful for Expectimax.
        
        # Compute mean and standard deviation
        mean_value = self.mean(values)
        std_dev = self.standard_deviation(values, mean_value)

        # If all values are equal, the deviation is 0, equal probability
        if std_dev == 0:
            return values[0]

        expected_value = 0
        total_weight = 0
        n = len(values)

        for i in range(n):
            # Normalize value using z-score
            normalized_value = (values[i] - mean_value) / std_dev

            # Convert to a positive weight using e^(-x)
            positive_weight = pow(1 / math.e, normalized_value)

            # Weighted sum
            expected_value += positive_weight * values[i]
            total_weight += positive_weight

        # Final expected value (weighted average)
        return expected_value / total_weight

    def getValidNextStates(self, state, is_white_turn):
        self.newBoardSim(state)
        valid_states = []
        if is_white_turn:
            brState = self.getPieceState(state, 8)
            bkState = self.getPieceState(state, 12)
            blackState = self.getBlackState(state)
            for nextW in self.getListNextStatesW(self.getWhiteState(state)):
                if bkState is not None and bkState[0:2] == nextW[0][0:2]:
                    continue
                newBlackState = blackState.copy()
                if brState is not None and brState[0:2] == nextW[0][0:2]:
                    newBlackState.remove(brState)
                full_state = nextW + newBlackState
                wk = self.getPieceState(full_state, 6)
                br = self.getPieceState(full_state, 8)
                if (abs(wk[0] - bkState[0]) <= 1 and abs(wk[1] - bkState[1]) <= 1) or (br is not None and (wk[0] == br[0] or wk[1] == br[1])):
                    if self.isWatchedWk(full_state):
                        continue
                valid_states.append(full_state)
        else:
            wrState = self.getPieceState(state, 2)
            wkState = self.getPieceState(state, 6)
            whiteState = self.getWhiteState(state)
            for nextB in self.getListNextStatesB(self.getBlackState(state)):
                if wkState is not None and wkState[0:2] == nextB[0][0:2]:
                    continue
                newWhiteState = whiteState.copy()
                if wrState is not None and wrState[0:2] == nextB[0][0:2]:
                    newWhiteState.remove(wrState)
                full_state = nextB + newWhiteState
                bk = self.getPieceState(full_state, 12)
                wr = self.getPieceState(full_state, 2)
                if (abs(bk[0] - wkState[0]) <= 1 and abs(bk[1] - wkState[1]) <= 1) or (wr is not None and (bk[0] == wr[0] or bk[1] == wr[1])):
                    if self.isWatchedBk(full_state):
                        continue
                valid_states.append(full_state)
        self.newBoardSim(state)
        return valid_states

    def get_all_states(self):
        # Guardem els estats com tuples de les posicions de la torre i el rei blancs
        states = []
        for rook1 in range(8):
            for rook2 in range(8):
                for king1 in range(8):
                        for king2 in range(8):
                            if len(pos := [(rook1,rook2),(king1,king2),(0,4)]) == len(set(pos)) and not (king1 <= 1 and abs(king2 - 4) <= 1):
                                states.append(((rook1,rook2),(king1,king2)))
        return states

    def get_valid_actions(self, state, bk_pos=(0, 4)):
        # Guardem les accions com tuples peça-novaPosició
        rook_pos, king_pos = state
        actions = []

        # Amb la torre avancem pas a pas a cadascuna de les 4 direccions
        for dr, dc in [(1, 0), (-1, 0), (0, 1), (0, -1)]:
            r, c = rook_pos[0] + dr, rook_pos[1] + dc
            while 0 <= r < 8 and 0 <= c < 8 and (r, c) != king_pos and (r, c) != bk_pos:
                actions.append(('R', (r, c)))
                r, c = r + dr, c + dc

        # Amb el rei veiem les 8 caselles buides al seu voltant
        for dr in (-1, 0, 1):
            for dc in (-1, 0, 1):
                if dr == 0 and dc == 0:
                    continue
                r, c = king_pos[0] + dr, king_pos[1] + dc
                if not (0 <= r < 8 and 0 <= c < 8):
                    continue
                if (r, c) == rook_pos or (r, c) == bk_pos:
                    continue
                if abs(r - bk_pos[0]) <= 1 and abs(c - bk_pos[1]) <= 1:
                    continue
                actions.append(('K', (r, c)))

        return actions
    
    # Retorna el nou estat ((torre), (rei)) després d'aplicar l'acció
    def apply_action(self, state, action):
        
        piece, pos = action
        rook_pos, king_pos = state
        return (pos, king_pos) if piece == 'R' else (rook_pos, pos)
    
    # Inicialitzem taula de Q
    def init_q_table(self):
        
        Q = {}
        for s in self.get_all_states():
            Q[s] = {a: 0.0 for a in self.get_valid_actions(s)}
        return Q
    
    # Pren la decisió en base a l'algorisme epsilon greedy
    def choose_action(self, Q, state, epsilon):
        valid_actions = self.get_valid_actions(state)
        if random.random() < epsilon:
            return random.choice(valid_actions)
        max_q = max(Q[state].values())
        best_actions = [a for a, q in Q[state].items() if q == max_q]
        return random.choice(best_actions)
    
    # Pren l'acció. Si stochastic = True, s'aplica drunken salior
    def step(self, state, intended_action, stochastic=False, success_prob=0.99):
        valid_actions = self.get_valid_actions(state)
        action = intended_action

        if stochastic and len(valid_actions) > 1:
            if random.random() > success_prob:
                other_actions = [a for a in valid_actions if a != intended_action]
                action = random.choice(other_actions)

        next_state = self.apply_action(state, action)

        return next_state, action

    def get_checkmate_states(self):
        final_states = set()
        for s in self.get_all_states():
            rook_pos, king_pos = s
            rp0, rp1 = rook_pos[0], rook_pos[1]
            kp0, kp1 = king_pos[0], king_pos[1]
            # Recordem que torre blanca = 2, rei blanc = 6, rei negre = 12
            if self.isBlackInCheckMate([[rp0, rp1, 2], [kp0, kp1, 6], [0, 4, 12]]):
                final_states.add(s)
        return final_states

    
    
    def q_learning(self, reward_fn,alpha=0.1,gamma=0.9,epsilon=0.2,
                stochastic=False,success_prob=0.99,
                max_episodes=5000,tol=1e-3,patience=20, 
                epsilon_decay = 0.9999, epsilon_minimum = 0.01):
        
        
        # Inicialitzem
        Q = self.init_q_table()
        history = [(0, copy.deepcopy(Q))]
        stable_episodes = 0
        converged_episode = max_episodes
        
        a, g, e = alpha, gamma, epsilon
        for episode_number in range(1, max_episodes + 1):
            

            

            state = ((7,0),(7,4))
            max_delta = 0.0

            

            steps = 0

            # Decaim epsilon per estabilitzar la cerca a prop del final
            e = max(epsilon_minimum, e * epsilon_decay)
            # Apliquem la formula d'iteració
            while state not in self.FINAL_STATES and steps < 200:
                # Triem la següent acció i estat
                action = self.choose_action(Q, state, e)
                next_state, _ = self.step(state, action, stochastic=stochastic, success_prob=success_prob)
                # Recompensa del següent estat
                r = reward_fn(next_state, self.FINAL_STATES)

                # Millor opció per l'estat següent => Q(s', a')
                max_next_q = 0.0 if next_state in self.FINAL_STATES else max(Q[next_state].values())

                # Apliquem la formula d'iteració
                old_q = Q[state][action]
                new_q = old_q + a * (r + g * max_next_q - old_q)
                Q[state][action] = new_q

                # Actualitzem el canvi màxim si cal i guardem el nou estat
                max_delta = max(max_delta, abs(new_q - old_q))
                state = next_state

                steps += 1

            if episode_number % 1000 == 0:
                if episode_number % 250 == 0:
                history.append((episode_number, copy.deepcopy(Q)))

            if max_delta < tol:
                stable_episodes += 1
                if stable_episodes >= patience:
                    converged_episode = episode_number
                    break
            else:
                stable_episodes = 0

        # Selecciona 4 taules: inicial, 2 intermitjos (~25% i ~60%) i final
        idx1 = max(1, len(history) // 4)
        idx2 = max(2, (len(history) * 3) // 5)
        snapshots = [
            history[0],
            history[min(idx1, len(history) - 1)],
            history[min(idx2, len(history) - 1)],
            history[-1],
        ]
        return Q, converged_episode, snapshots

    def reward_a(self, state, final_states):
        if state in final_states:
            return 100
        else:
            return -1
    
    def reward_b(self, state, final_states):
        if state in final_states:
            return 100

        rook_pos, king_pos = state
        # Distancia real en movimientos de rey hasta (2, 4)
        d_king = max(abs(king_pos[0] - 2), abs(king_pos[1] - 4))
        # 0 si la torre ya está en fila 0 a salvo del rey negro, 1 en caso contrario
        d_rook = 0 if (rook_pos[0] == 0 and abs(rook_pos[1] - 4) > 1) else 1

        # Penalización proporcional a la heurística (mínimo -1 para evitar bucles de coste 0)
        return -max(1, d_king + d_rook)

    def extract_optimal_path(self, Q, start =((7,0),(7,4)), max_steps = 50):
        state = start
        path_states = [state]
        path_actions = []

        for i in range(max_steps):
            if state in self.FINAL_STATES:
                break
            best_action = max(Q[state], key=Q[state].get)
            state = self.apply_action(state, best_action)
            # Si trobe un bucle, trenquem
            if state in path_states:
                break
            path_states.append(state)
            path_actions.append(best_action)
        return path_states, path_actions

    # Imprimir estat
    def print_state(self, state):
                
        rook_pos = state[0]
        king_pos = state[1]

        self.newBoardSim([[rook_pos[0], rook_pos[1], 2], [king_pos[0], king_pos[1], 6], [0, 4, 12]])
        self.chess.boardSim.print_board()

    # Heurística per calcular la distància de Chebyshev entre l'estat actual i el checkmate
    # L'estat és ((fila_torre, col_torre), (fila_rei, col_rei)); el rei negre és fix a (0,4)
    def h(self, state):
        rook_pos, king_pos = state

        # Usem distancia de Chebyshev, quantitat de moviments del rei per arribar a la nostra casella
        h_king = max(abs(king_pos[0] - 2), abs(king_pos[1] - 4))

        # Llista amb totes les columnes on, si la torre esta ala fila 0, es fa checkmate
        target_rook_cols = [0, 1, 2, 6, 7]

        # Calcula la quantitat de moviments necessaria per arribar a una columna i fila valida
        h_rook = int((rook_pos[0] != 0)) + int((rook_pos[1] not in target_rook_cols ))
        return h_king + h_rook

    # Recompensa basada en l'heurística: com més a prop del checkmate, menys penalització
    def reward_h(self, state, final_states):
        if state in final_states:
            return 100
        return -self.h(state)

    def run_experiment(self, name, reward_fn, alpha, gamma, epsilon, stochastic=False, success_prob=0.99):
    def run_experiment(self, name, reward_fn, alpha, gamma, epsilon, stochastic=False):
        print(len(self.get_all_states()))
        print("\n" + "=" * 60)
        print(f"EXPERIMENT: {name}")
        print(f"Paràmetres: alpha={alpha}, gamma={gamma}, epsilon={epsilon}, stochastic={stochastic}")
        print("=" * 60)
        for seed in [0, 1, 4, 42]:
            random.seed(seed)
            Q, ep, snapshots = self.q_learning(
                reward_fn=reward_fn,
                alpha=alpha,
                gamma=gamma,
                epsilon=epsilon,
                stochastic=stochastic,
            )

            states, actions = self.extract_optimal_path(Q)
            print(f"\nConvergència trobada a l'iteració: {ep}")
            print(f"Camí d'accions òptim: {actions}")
            print(f"Camí d'estats: {states}")

        for state in states:
            self.print_state(state)

        labels = ["Inicial", "Intermedia 1", "Intermedia 2", "Final"]
        for label, (snap_ep, snap_q) in zip(labels, snapshots):
            print(f"\n=== {label} (Episodio {snap_ep}) ===")
            for s in states[:-1]:  # Todos los estados del camino óptimo menos el jaque mate
                best_a = max(snap_q[s], key=snap_q[s].get)
                print(f"Estado {s} -> Mejor acción: {best_a} | Q = {snap_q[s][best_a]:.2f}")

            for state in states:
                self.print_state(state)
            print(f"longitud del camí: {len(actions)}")
if __name__ == "__main__":

    aichess = Aichess(np.zeros((8,8)), False)

    alpha, gamma, epsilon = 1, 0.9, 0.3
    stochastic = False

    aichess.run_experiment("Exercici 2", 
                           aichess.reward_h,
                           alpha,
                           gamma,
                           epsilon,
                           stochastic)
    aichess.run_experiment(
        "Exercici 2c - Drunken Sailor",
        aichess.reward_b,
        alpha=0.1,
        gamma=0.9,
        epsilon=0.3,
        stochastic=True,
        success_prob=0.95)

    """
    print("\n" + "=" * 80)
    print(f"{'Simulació':<10} | {'Prof. Blanques':<14} | {'Prof. Negres':<12} | {'Resultat':<24} | {'Torns':<6} | {'Temps (s)':<9}")
    print("-" * 80)
    for idx, depthW, depthB, winner, turns, elapsed in results:
        print(f"{idx:<10} | {depthW:<14} | {depthB:<12} | {winner:<24} | {turns:<6} | {elapsed:<9.2f}")
    print("=" * 80)
    """