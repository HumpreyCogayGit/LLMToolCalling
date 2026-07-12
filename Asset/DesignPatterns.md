# Design Patterns in Software Engineering

## Description
A comprehensive guide to essential design patterns used in software engineering, including their definitions, use cases, and implementation examples.

## Introduction

Design patterns are reusable solutions to common problems in software design. They represent best practices that have been refined over decades of software development experience. By using design patterns, developers can create more maintainable, flexible, and scalable code architectures.

This document covers five fundamental design patterns that are widely used across different programming languages and application domains:

1. **Singleton Pattern** - Ensures a class has only one instance
2. **Factory Method Pattern** - Creates objects without specifying exact classes
3. **Observer Pattern** - Defines object dependencies for state changes
4. **Strategy Pattern** - Encapsulates interchangeable algorithms
5. **Adapter Pattern** - Allows incompatible interfaces to work together

---

## 1. Singleton Pattern

### Overview
The Singleton pattern ensures that a class has only one instance and provides a global point of access to it. This is useful when exactly one object is needed to coordinate actions across the system, such as configuration managers, database connection pools, or logging services.

### Use Cases
- Configuration management systems
- Database connection pooling
- Logging services
- Cache managers
- Thread pools

### Sample Code (Python)

```python
class Singleton:
    _instance = None
    
    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        return cls._instance
    
    def __init__(self):
        self.data = []

# Usage
singleton1 = Singleton()
singleton2 = Singleton()
print(singleton1 is singleton2)  # True - same instance
```

---

## 2. Factory Method Pattern

### Overview
The Factory Method pattern defines an interface for creating objects but lets subclasses decide which class to instantiate. This promotes loose coupling by eliminating the need to bind application-specific classes into the code, allowing the system to be independent of how its objects are created.

### Use Cases
- Database access layers (SQL vs NoSQL)
- UI component creation across platforms
- Document processing systems
- Plugin architectures
- Payment gateway integrations

### Sample Code (Python)

```python
from abc import ABC, abstractmethod

class Creator(ABC):
    @abstractmethod
    def factory_method(self):
        pass
    
    def some_operation(self):
        product = self.factory_method()
        return f"Creator: {product.operation()}"

class ConcreteCreator1(Creator):
    def factory_method(self):
        return ProductA()

class ConcreteCreator2(Creator):
    def factory_method(self):
        return ProductB()

class Product(ABC):
    @abstractmethod
    def operation(self):
        pass

class ProductA(Product):
    def operation(self):
        return "Product A"

class ProductB(Product):
    def operation(self):
        return "Product B"

# Usage
creator1 = ConcreteCreator1()
print(creator1.some_operation())  # Creator: Product A

creator2 = ConcreteCreator2()
print(creator2.some_operation())  # Creator: Product B
```

---

## 3. Observer Pattern

### Overview
The Observer pattern defines a one-to-many dependency between objects so that when one object changes state, all its dependents are notified and updated automatically. This is essential for implementing distributed event-handling systems where subjects need to notify multiple observers of state changes.

### Use Cases
- Event handling systems
- Model-View-Controller (MVC) architectures
- Real-time data updates
- Notification systems
- Stock market tickers

### Sample Code (Python)

```python
from abc import ABC, abstractmethod

class Observer(ABC):
    @abstractmethod
    def update(self, message: str):
        pass

class Subject:
    def __init__(self):
        self._observers = []
        self._state = None
    
    def attach(self, observer: Observer):
        self._observers.append(observer)
    
    def detach(self, observer: Observer):
        self._observers.remove(observer)
    
    def notify(self):
        for observer in self._observers:
            observer.update(self._state)
    
    @property
    def state(self):
        return self._state
    
    @state.setter
    def state(self, value):
        self._state = value
        self.notify()

class ConcreteObserver(Observer):
    def __init__(self, name: str):
        self.name = name
    
    def update(self, message: str):
        print(f"{self.name} received: {message}")

# Usage
subject = Subject()
observer1 = ConcreteObserver("Email")
observer2 = ConcreteObserver("SMS")

subject.attach(observer1)
subject.attach(observer2)

subject.state = "New notification available!"
```

---

## 4. Strategy Pattern

### Overview
The Strategy pattern defines a family of algorithms, encapsulates each one, and makes them interchangeable. This allows the algorithm to vary independently from clients that use it. It promotes open/closed principle by enabling new strategies without modifying existing code.

### Use Cases
- Payment processing systems (credit card, PayPal, crypto)
- Sorting algorithms selection
- Compression methods
- Navigation routes
- Image filters and effects

### Sample Code (Python)

```python
from abc import ABC, abstractmethod

class Strategy(ABC):
    @abstractmethod
    def execute(self, data: str) -> str:
        pass

class ConcreteStrategyA(Strategy):
    def execute(self, data: str) -> str:
        return f"Processed by A: {data.upper()}"

class ConcreteStrategyB(Strategy):
    def execute(self, data: str) -> str:
        return f"Processed by B: {data.lower()}"

class Context:
    def __init__(self, strategy: Strategy):
        self._strategy = strategy
    
    def set_strategy(self, strategy: Strategy):
        self._strategy = strategy
    
    def execute_strategy(self, data: str) -> str:
        return self._strategy.execute(data)

# Usage
context = Context(ConcreteStrategyA())
print(context.execute_strategy("hello"))  # Processed by A: HELLO

context.set_strategy(ConcreteStrategyB())
print(context.execute_strategy("HELLO"))  # Processed by B: hello
```

---

## 5. Adapter Pattern

### Overview
The Adapter pattern allows objects with incompatible interfaces to collaborate. It acts as a bridge between two incompatible interfaces, converting the interface of a class into another interface that clients expect. This promotes code reuse and decoupling.

### Use Cases
- Legacy system integration
- Third-party API compatibility
- Database migration scenarios
- Plugin systems
- Cross-platform UI components

### Sample Code (Python)

```python
class Target:
    def request(self):
        return "Target interface"

class Adaptee:
    def specific_request(self):
        return "Adaptee interface"

class Adapter(Target):
    def __init__(self, adaptee: Adaptee):
        self._adaptee = adaptee
    
    def request(self):
        return f"Adapter: {self._adaptee.specific_request()}"

# Usage
target = Target()
print(target.request())  # Target interface

adaptee = Adaptee()
adapter = Adapter(adaptee)
print(adapter.request())  # Adapter: Adaptee interface
```

---

## Conclusion

These five design patterns represent fundamental building blocks for creating robust and maintainable software systems. Understanding when and how to apply each pattern is crucial for effective software architecture. Remember that while patterns provide proven solutions, they should be applied judiciously based on specific project requirements rather than used indiscriminately.

**Key Takeaways:**
- Choose the right pattern for your specific problem domain
- Consider the complexity trade-offs before implementing
- Patterns work best when combined with other design principles
- Always document why a particular pattern was chosen

---

*Document created for software engineering reference purposes.*