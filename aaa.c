#include <stdio.h>

#define MAXSIZE 100

typedef struct
{
    int data[MAXSIZE];
    int front;
    int rear;
} queue;

void initqueue(queue* q)
{
    q->front = q->rear = 0;
}

int enqueue(queue* q, int value)
{
    if ((q->rear + 1) % MAXSIZE == q->front)
    {
        return 0;
    }
    q->data[q->rear] = value;
    q->rear = (q->rear + 1) % MAXSIZE;
    return 1;
}

int dequeue(queue* q, int* value)
{
    if (q->front == q->rear)
    {
        return 0;
    }
    *value = q->data[q->front];
    q->front = (q->front + 1) % MAXSIZE;
    return 1;
}

int queueempty(queue* q)
{
    return q->front == q->rear;
}

typedef struct
{
    queue q1;
    queue q2;
} stack;

void initstack(stack* s)
{
    initqueue(&s->q1);
    initqueue(&s->q2);
}

int push(stack* s, int value)
{
    return enqueue(&s->q1, value);
}

int pop(stack* s, int* value)
{
    if (queueempty(&s->q1))
    {
        return 0;
    }
    int temp;
    while (!queueempty(&s->q1) && ((s->q1.front + 1) % MAXSIZE != s->q1.rear))
    {
        dequeue(&s->q1, &temp);
        enqueue(&s->q2, temp);
    }
    dequeue(&s->q1, value);

    queue tq = s->q1;
    s->q1 = s->q2;
    s->q2 = tq;
    return 1;
}

int gettop(stack* s, int* value)
{
    if (queueempty(&s->q1))
    {
        return 0;
    }
    int temp;
    while (!queueempty(&s->q1) && ((s->q1.front + 1) % MAXSIZE != s->q1.rear))
    {
        dequeue(&s->q1, &temp);
        enqueue(&s->q2, temp);
    }
    dequeue(&s->q1, value);
    enqueue(&s->q2, *value);

    queue tq = s->q1;
    s->q1 = s->q2;
    s->q2 = tq;
    return 1;
}

int stackempty(stack* s)
{
    return queueempty(&s->q1);
}

int main(void)
{
    stack st;
    initstack(&st);
    int ret;

    push(&st, 1);
    push(&st, 2);
    push(&st, 3);

    gettop(&st, &ret);
    printf("top: %d\n", ret);

    pop(&st, &ret);
    printf("pop: %d\n", ret);

    gettop(&st, &ret);
    printf("top: %d\n", ret);

    pop(&st, &ret);
    printf("pop: %d\n", ret);

    return 0;
}
